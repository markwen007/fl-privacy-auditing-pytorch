"""课程延伸模块：链上可验证联邦隐私审计存证原型（默克尔树 + 哈希链）单元测试。"""

from __future__ import annotations

import copy

import torch

from src.audit_ledger import (
    ClientAuditRecord,
    MerkleTree,
    VerifiableFLAuditLedger,
    hash_model_state_dict,
)


def test_model_hash_determinism_and_avalanche() -> None:
    """验证模型指纹的确定性与单比特雪崩敏感性。"""
    sd1 = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])}
    sd2 = {"b": torch.tensor([3.0]), "a": torch.tensor([1.0, 2.0])}
    assert hash_model_state_dict(sd1) == hash_model_state_dict(sd2)

    sd3 = {"a": torch.tensor([1.0, 2.000001]), "b": torch.tensor([3.0])}
    assert hash_model_state_dict(sd1) != hash_model_state_dict(sd3)


def test_ledger_merkle_proof_and_tamper_detection() -> None:
    """验证合法存证整链通过、默克尔包含性证明正确，以及任意细微篡改 100% 检出定位。"""
    ledger = VerifiableFLAuditLedger()

    for r in range(5):
        recs = [
            ClientAuditRecord(
                round_id=r,
                client_id=cid,
                model_scope="local",
                fta_auc=0.75 + 0.01 * cid,
                fta_tpr_at_05_fpr=0.10 + 0.02 * r,
                fta_tpr_at_1_fpr=0.15 + 0.02 * r,
                dp_sigma=0.0,
                dp_epsilon=None,
            )
            for cid in range(4)
        ]
        blk, elapsed_ms = ledger.append_round_block(
            round_id=r,
            global_model_hash=f"model_hash_round_{r:03d}" + "a" * 45,
            records=recs,
        )
        assert elapsed_ms >= 0.0
        assert len(blk.block_hash) == 64

    # 1. 合法整链校验通过
    ok, errs = ledger.verify_chain()
    assert ok and len(errs) == 0

    # 2. 默克尔包含性证明验证（测试第 2 轮第 3 个客户端）
    proof = ledger.get_inclusion_proof(block_index=2, record_index=3)
    target_leaf = ledger.blocks[2].records[3].leaf_hash()
    assert MerkleTree.verify_proof(target_leaf, proof, ledger.blocks[2].merkle_root)

    # 3. 篡改场景 A：恶意方悄悄把第 2 轮客户端 3 的泄露率从 0.19 改成 0.01 谎称合规
    tampered_a = copy.deepcopy(ledger)
    tampered_a.blocks[2].records[3].fta_tpr_at_1_fpr = 0.01
    ok_a, errs_a = tampered_a.verify_chain()
    assert not ok_a
    assert any("Block #2" in e and "merkle_root" in e for e in errs_a)
    assert not MerkleTree.verify_proof(
        tampered_a.blocks[2].records[3].leaf_hash(), proof, ledger.blocks[2].merkle_root
    )

    # 4. 篡改场景 B：恶意方企图重算第 2 轮默克尔根和第 2 轮区块头哈希来掩盖篡改，
    #    但无法修改第 3 轮的 prev_block_hash，整链仍 100% 检出断裂！
    tampered_b = copy.deepcopy(tampered_a)
    blk2 = tampered_b.blocks[2]
    blk2.merkle_root = MerkleTree([r.leaf_hash() for r in blk2.records]).root
    blk2.block_hash = blk2.compute_header_hash()
    ok_b, errs_b = tampered_b.verify_chain()
    assert not ok_b
    assert any("Block #3" in e and "prev_block_hash" in e for e in errs_b)
