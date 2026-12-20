from collections import Counter

from experiments.relay_distillation.fit_compatibility import compatibility


def test_same_three_tables_can_force_more_errors_than_the_imitation_budget():
    ids = ["a","b","c","d"]
    def counts(errors):
        return {t:Counter(correct=100-e, wrong=e, tie=92) for t,e in zip(ids,errors,strict=True)}
    # Each input type has a triple with <=20 non-tied errors, but none in common.
    teacher = {"source":counts([21,0,0,0]), "faithful":counts([0,21,0,0])}
    answer = compatibility(ids, teacher)
    assert not answer["ideal_independent_signs_can_pass"]
    assert len(answer["triples"]) == 4
    assert all(any(tr["types"][k]["feasible"] for tr in answer["triples"]) for k in teacher)
    # Exactly 95% remains sufficient. Ninety-two teacher ties per table cost nothing.
    teacher["source"] = counts([20,0,0,0])
    answer = compatibility(ids, teacher)
    assert answer["ideal_independent_signs_can_pass"]
    only = [tr for tr in answer["triples"] if tr["feasible"]]
    assert len(only)==1 and only[0]["tables"]==["a","c","d"]
    assert only[0]["types"]["source"] == dict(non_tied=400,teacher_ties=368,
        allowed_disagreements=20,forced_disagreements=20,maximum_agreements=380,feasible=True)
    teacher["faithful"]={t:Counter(tie=192) for t in ids}
    assert not compatibility(ids,teacher)["ideal_independent_signs_can_pass"]
