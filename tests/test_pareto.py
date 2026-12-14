"""Pareto 支配关系、非支配筛选、排序与加权决策测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.pareto import (
    choose_weighted_compromise,
    dominates,
    ideal_point_distance,
    non_dominated_mask,
    non_dominated_sort,
    normalize_minmax,
    pareto_front_indices,
)


def test_dominates_basic_relations():
    assert dominates([1.0, 1.0], [2.0, 2.0])
    assert dominates([1.0, 2.0], [1.0, 3.0])
    assert not dominates([1.0, 2.0], [2.0, 1.0])
    assert not dominates([1.0, 1.0], [1.0, 1.0])  # 相等不构成支配
    assert not dominates([2.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        dominates([1.0], [1.0, 2.0])


def test_non_dominated_mask_known_set():
    objectives = np.array(
        [
            [1.0, 2.0],
            [2.0, 1.0],
            [2.0, 2.0],
            [1.0, 3.0],
        ]
    )
    mask = non_dominated_mask(objectives)
    assert mask.tolist() == [True, True, False, False]
    assert pareto_front_indices(objectives).tolist() == [0, 1]


def test_non_dominated_sort_ranks():
    objectives = np.array(
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [1.0, 3.0],
        ]
    )
    ranks = non_dominated_sort(objectives)
    # 第一前沿: (1,1)；第二前沿: (2,2) 与 (1,3) 互不支配；第三前沿: (3,3)
    assert ranks.tolist() == [0, 1, 2, 1]


def test_non_dominated_sort_all_equal_are_one_front():
    objectives = np.tile(np.array([[5.0, 5.0, 5.0]]), (6, 1))
    ranks = non_dominated_sort(objectives)
    assert np.all(ranks == 0)
    assert non_dominated_mask(objectives).all()


def test_normalize_minmax():
    f = np.array([[1.0, 10.0], [5.0, 5.0], [10.0, 1.0]])
    normalized = normalize_minmax(f)
    assert np.allclose(normalized[:, 0], [0.0, 4.0 / 9.0, 1.0])
    assert np.allclose(normalized[:, 1], [1.0, 4.0 / 9.0, 0.0])
    # 常数目标列归一化为 0
    constant = normalize_minmax(np.array([[2.0, 3.0], [2.0, 5.0], [2.0, 4.0]]))
    assert np.allclose(constant[:, 0], 0.0)


def test_weighted_compromise_choice():
    objectives = np.array([[1.0, 10.0], [5.0, 5.0], [10.0, 1.0]])
    decision = choose_weighted_compromise(objectives, [0.5, 0.5])
    assert decision.chosen_index == 1
    assert np.allclose(decision.weights, [0.5, 0.5])
    # 权重偏向第一目标时应选择第一目标最优解
    decision_first = choose_weighted_compromise(objectives, [0.9, 0.1])
    assert decision_first.chosen_index == 0
    with pytest.raises(ValueError):
        choose_weighted_compromise(objectives, [1.0])


def test_weighted_compromise_candidate_indices_mapping():
    objectives = np.array([[1.0, 10.0], [5.0, 5.0], [10.0, 1.0]])
    decision = choose_weighted_compromise(
        objectives, [0.5, 0.5], candidate_indices=[7, 8, 9]
    )
    assert decision.candidate_indices.tolist() == [7, 8, 9]
    assert decision.candidate_indices[decision.chosen_index] == 8


def test_ideal_point_distance():
    objectives = np.array([[0.0, 0.0], [1.0, 1.0]])
    distances = ideal_point_distance(objectives, [1.0, 1.0])
    assert distances[0] == pytest.approx(0.0)
    assert distances[1] == pytest.approx(np.sqrt(2.0))


def test_invalid_objective_matrix_raises():
    with pytest.raises(ValueError):
        non_dominated_mask(np.array([1.0, 2.0]))
