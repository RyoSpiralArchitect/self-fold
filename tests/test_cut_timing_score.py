from experiments.relay_distillation.cut_timing_score import Unit, collapse, donor_pair, transition


def test_margin_uses_both_ordered_donors_and_strict_ties_fail():
    def side(margins, target, correct, selected):
        return ({"set0": dict(target=target, retained=True, joint=target, addressed_hits=correct,
                              other_hits=6, greedy_hits=7, selected=selected)},
                {("set0",0):margins[0],("set0",1):margins[1]})

    donor0 = side((-0.5,-1), True, 2, (0,0))
    donor1 = side((0,2), False, 1, (None,1))
    value = donor_pair(donor0, donor1, "set0")
    assert value["positive_shift_both"] and value["retained"]
    assert value["donor_gaps"] == [0.5, 3]
    assert not value["target"] and not value["joint"]
    assert value["target_ties"] == 1 and value["addressed_hits"] == 3


def test_matched_transition_and_joint_across_orders():
    yes = dict(target=True, retained=True, joint=True, any_target_tie=False)
    no = dict(target=False, retained=True, joint=False, any_target_tie=True)
    b = transition([no,yes,yes,no], [yes,no,yes,no], "joint")
    assert (b["gain"],b["loss"],b["both"],b["neither"]) == (1,1,1,1)
    assert b["gain_with_target_tie_before"] == b["loss_with_target_tie_after"] == 1
    units = [Unit("t",cl,cue,"set0",True,{"early8": no if cl == cue == 1 else yes})
             for cl in range(2) for cue in range(2)]
    assert collapse(units,"early8",("table","op")) == dict(n=1,target=0,retained=1,joint=0)


def test_factorial_preserves_the_outcome_of_each_matched_intervention():
    from experiments.relay_distillation.cut_timing_score import factorial
    routes = ("early_suffix","late_suffix","restored","full")
    units = [Unit("t",0,0,op,True,{r:dict.fromkeys(("target","retained","joint"),b)
                                    for r,b in zip(routes,pattern,strict=True)})
             for op,pattern in (("set0",(0,0,1,1)),("set1",(0,0,0,1)))]
    table = factorial(units)["metrics"]["target"]
    assert table["patterns"]["0011"] == table["patterns"]["0001"] == 1
    assert table["difference_in_differences_count"] == 1
