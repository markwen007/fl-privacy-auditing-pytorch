"""课程延伸模块：基于默克尔树与哈希链的可验证联邦隐私审计存证原型 (Verifiable FL Audit Ledger).

【小白导读——为什么把“区块链默克尔存证”和“联邦学习隐私审计”结合起来？】
这正是本课程《区块链与隐私计算》的核心教学主线——“可信流通 + 隐私保护”：
  - 原论文解决了“参与方如何低开销地算清隐私泄露风险（FTA）”的问题；
  - 但在真实的跨机构联邦协作（比如多家医院或银行联合建模，需满足 GDPR 数据保护影响评估 DPIA 合规审计）中，
    会出现一个新的信任难题：**如果恶意协调方或某一方事后偷偷篡改历史审计报告（比如把 43% 的隐私泄露率改成 1% 谎称“合规”），
    或者悄悄换掉了某轮的聚合模型权重，监管方怎么发现？**
  - 本模块设计了一个轻量、完全不暴露任何原始样本数据的 **链上可验证联邦隐私审计账本**：
      1. **零原始数据上链**：上链的只有加密摘要——每轮全局模型权重的 SHA-256 指纹 `global_model_hash`，
         以及脱敏后的各客户端审计记录（`client_id`, `fta_auc`, `fta_tpr_at_1_fpr`, `dp_sigma`, `dp_epsilon`）。
      2. **默克尔树压缩 (Merkle Tree)**：把本轮所有客户端的审计叶子哈希两两合并成唯一的 `merkle_root`，
         任何监管者只需 O(log K) 条兄弟哈希路径（Merkle Proof）即可验证某个客户端某轮的审计记录从未被篡改！
      3. **区块哈希链 (Hash Chain)**：第 t 轮区块的哈希 `block_hash = SHA256(header + prev_block_hash + merkle_root)`，
         一环扣一环。只要有人修改哪怕历史某一轮审计指标小数点后第 4 位，整条后续哈希链立刻雪崩式报警并精确定位篡改位置！
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch


def sha256_hex(data: bytes | str) -> str:
    """计算输入字节流或 UTF-8 字符串的 SHA-256 十六进制摘要。"""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def hash_model_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    """对 PyTorch 模型 `state_dict` 按确定性排序计算唯一 SHA-256 密码学指纹。

    【工程细节】
    按参数名 `sorted(state_dict.keys())` 依次把每个张量转到 CPU 连续内存字节流喂给 SHA-256，
    确保完全相同的权重在不同设备上算出的模型指纹 100% 一致；哪怕一个权重改动 1 个比特，指纹彻底改变。
    """
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        hasher.update(key.encode("utf-8"))
        tensor = state_dict[key].detach().cpu().contiguous()
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


@dataclass
class ClientAuditRecord:
    """单个客户端在某一联邦通信轮次上的脱敏隐私审计叶子记录（不含任何原始数据）。"""

    round_id: int
    client_id: int
    model_scope: str  # "local" 或 "global"
    fta_auc: float
    fta_tpr_at_05_fpr: float
    fta_tpr_at_1_fpr: float
    dp_sigma: float
    dp_epsilon: float | None  # 无 DP 时为 None

    def canonical_json(self) -> str:
        """生成键名严格排序、无多余空格的规范 JSON 字符串，确保哈希确定性。"""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def leaf_hash(self) -> str:
        """计算该审计叶子节点的 SHA-256 哈希（带 `leaf:` 域分隔前缀防止二阶原像攻击）。"""
        return sha256_hex("leaf:" + self.canonical_json())


class MerkleTree:
    """标准二进制 SHA-256 默克尔树实现（支持任意数量叶子与 O(log K) 包含性证明）。"""

    def __init__(self, leaf_hashes: list[str]) -> None:
        if not leaf_hashes:
            raise ValueError("默克尔树至少需要 1 个叶子节点！")
        self.leaves: list[str] = list(leaf_hashes)
        self.levels: list[list[str]] = [self.leaves]
        self._build()

    @staticmethod
    def _combine(left: str, right: str) -> str:
        """内部节点哈希函数（带 `node:` 域分隔前缀，符合现代区块链安全规范）。"""
        return sha256_hex(f"node:{left}|{right}")

    def _build(self) -> None:
        """自底向上逐层归约，直到构建出唯一的根节点 `merkle_root`。"""
        current = self.leaves
        while len(current) > 1:
            next_level: list[str] = []
            for i in range(0, len(current), 2):
                left = current[i]
                # 奇数个节点时复制最后一个节点配对（比特币标准做法）
                right = current[i + 1] if (i + 1) < len(current) else left
                next_level.append(self._combine(left, right))
            self.levels.append(next_level)
            current = next_level

    @property
    def root(self) -> str:
        """返回默克尔根哈希（64 位十六进制 SHA-256）。"""
        return self.levels[-1][0]

    def get_proof(self, leaf_index: int) -> list[dict[str, str]]:
        """为第 `leaf_index` 个叶子生成包含性证明路径 `[{"position": "left"|"right", "hash": ...}]`。"""
        if leaf_index < 0 or leaf_index >= len(self.leaves):
            raise IndexError(f"叶子索引越界: {leaf_index}")

        proof: list[dict[str, str]] = []
        idx = leaf_index
        for level in self.levels[:-1]:
            is_right_child = (idx % 2 == 1)
            sibling_idx = idx - 1 if is_right_child else idx + 1
            sibling_hash = level[sibling_idx] if sibling_idx < len(level) else level[idx]
            proof.append(
                {
                    "position": "left" if is_right_child else "right",
                    "hash": sibling_hash,
                }
            )
            idx //= 2
        return proof

    @classmethod
    def verify_proof(cls, leaf_hash: str, proof: list[dict[str, str]], expected_root: str) -> bool:
        """仅凭单个叶子哈希、O(log K) 证明路径和区块头中的 `merkle_root` 验证审计记录真实性。"""
        current = leaf_hash
        for step in proof:
            if step["position"] == "left":
                current = cls._combine(step["hash"], current)
            elif step["position"] == "right":
                current = cls._combine(current, step["hash"])
            else:
                return False
        return current == expected_root


@dataclass
class AuditBlock:
    """联邦隐私审计链上的单个区块。"""

    block_index: int
    round_id: int
    timestamp_ns: int
    prev_block_hash: str
    global_model_hash: str
    merkle_root: str
    records: list[ClientAuditRecord]
    block_hash: str = ""

    def compute_header_hash(self) -> str:
        """依据区块头所有密码学承诺字段计算当前区块唯一哈希。"""
        header = {
            "block_index": self.block_index,
            "round_id": self.round_id,
            "timestamp_ns": self.timestamp_ns,
            "prev_block_hash": self.prev_block_hash,
            "global_model_hash": self.global_model_hash,
            "merkle_root": self.merkle_root,
            "record_count": len(self.records),
        }
        return sha256_hex("block:" + json.dumps(header, sort_keys=True, separators=(",", ":")))

    def serialized_bytes_size(self) -> int:
        """统计该区块序列化为 JSON 后的精确字节体积（用于量化链上存储开销）。"""
        payload = {
            "block_index": self.block_index,
            "round_id": self.round_id,
            "timestamp_ns": self.timestamp_ns,
            "prev_block_hash": self.prev_block_hash,
            "global_model_hash": self.global_model_hash,
            "merkle_root": self.merkle_root,
            "block_hash": self.block_hash,
            "records": [asdict(r) for r in self.records],
        }
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


class VerifiableFLAuditLedger:
    """可验证联邦学习隐私审计存证账本（管理创世链、区块追加、证明生成与篡改审计）。"""

    GENESIS_PREV_HASH: str = "0" * 64

    def __init__(self) -> None:
        self.blocks: list[AuditBlock] = []
        self._trees: list[MerkleTree] = []

    def append_round_block(
        self,
        round_id: int,
        global_model_hash: str,
        records: list[ClientAuditRecord],
    ) -> tuple[AuditBlock, float]:
        """将某一联邦轮次的全局模型指纹与各客户端审计记录封装上链，返回 `(新区块, 存证耗时 ms)`。"""
        t0 = time.perf_counter()
        leaf_hashes = [rec.leaf_hash() for rec in records]
        tree = MerkleTree(leaf_hashes)
        prev_hash = self.blocks[-1].block_hash if self.blocks else self.GENESIS_PREV_HASH

        block = AuditBlock(
            block_index=len(self.blocks),
            round_id=round_id,
            timestamp_ns=time.time_ns(),
            prev_block_hash=prev_hash,
            global_model_hash=global_model_hash,
            merkle_root=tree.root,
            records=list(records),
        )
        block.block_hash = block.compute_header_hash()
        self.blocks.append(block)
        self._trees.append(tree)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return block, elapsed_ms

    def get_inclusion_proof(self, block_index: int, record_index: int) -> list[dict[str, str]]:
        """获取指定区块中某条客户端审计记录的默克尔包含性证明。"""
        return self._trees[block_index].get_proof(record_index)

    def verify_chain(self) -> tuple[bool, list[str]]:
        """全链完整性校验：同时检查默克尔根重算、区块头哈希重算与跨区块前序哈希连续性。

        Returns:
            `(is_valid, error_messages)`；若发现任何篡改，精确报告出错的区块编号与原因。
        """
        errors: list[str] = []
        expected_prev = self.GENESIS_PREV_HASH

        for idx, blk in enumerate(self.blocks):
            if blk.prev_block_hash != expected_prev:
                errors.append(
                    f"Block #{idx} (round {blk.round_id}): prev_block_hash 断裂，疑似历史区块被篡改！"
                )
            recomputed_tree = MerkleTree([r.leaf_hash() for r in blk.records])
            if recomputed_tree.root != blk.merkle_root:
                errors.append(
                    f"Block #{idx} (round {blk.round_id}): merkle_root 不匹配，疑似客户端审计记录被篡改！"
                )
            recomputed_hash = blk.compute_header_hash()
            if recomputed_hash != blk.block_hash:
                errors.append(
                    f"Block #{idx} (round {blk.round_id}): block_hash 不匹配，疑似区块头或模型指纹被篡改！"
                )
            expected_prev = blk.block_hash

        return len(errors) == 0, errors

    def total_storage_kb(self) -> float:
        """返回整条审计账本的序列化总存储大小（KB）。"""
        total_bytes = sum(b.serialized_bytes_size() for b in self.blocks)
        return total_bytes / 1024.0
