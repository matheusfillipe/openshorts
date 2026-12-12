import story_cut


def words(*spans):
    return [{"w": "x", "s": s, "e": e} for s, e in spans]


def test_pauses_are_the_gaps_between_words_and_after_the_last():
    gaps = story_cut.pauses(words((1.0, 2.0), (2.05, 3.0), (4.0, 5.0)), 6.0)
    assert gaps == [(0.0, 1.0), (3.0, 4.0), (5.0, 6.0)]


def test_a_cut_inside_a_word_moves_into_the_nearest_pause():
    gaps = story_cut.pauses(words((1.0, 2.0), (3.0, 4.0)), 10.0)
    assert story_cut.snap(1.6, gaps, -1) == 0.9
    assert story_cut.snap(3.8, gaps, +1) == 4.1


def test_a_cut_in_a_pause_keeps_its_distance_from_the_words():
    gaps = story_cut.pauses(words((1.0, 2.0), (3.0, 4.0)), 10.0)
    assert story_cut.snap(2.5, gaps, -1) == 2.5
    assert story_cut.snap(2.01, gaps, -1) == 2.1


def test_no_pause_in_reach_drops_the_cut():
    long_speech = words(*[(t * 0.5, t * 0.5 + 0.49) for t in range(40)])
    gaps = story_cut.pauses(long_speech, 20.0)
    assert story_cut.snap(10.2, gaps, +1) is None


def test_a_source_ending_mid_sentence_ends_the_last_shot_in_the_pause_before():
    speech = words((50.0, 52.0), (53.0, 59.95))
    notes = [{"unusable": False}] * 12
    plan = {"shots": [{"start": 40.0, "end": 59.9, "role": "resolution", "why": ""}]}
    shot = story_cut.finalize(plan, speech, notes, 5, 60.0)[-1]
    assert 52.0 < shot["end"] < 53.0


def test_shots_skip_frames_marked_unusable():
    notes = [{"unusable": i == 2} for i in range(6)]
    assert story_cut.usable_span(5.0, 25.0, notes, 5) == (15.0, 25.0)
    assert story_cut.usable_span(10.0, 15.0, notes, 5) is None


def test_long_sources_get_fewer_timeline_rows():
    assert story_cut.row_step(3600) == 5
    assert story_cut.row_step(6 * 3600) == 30
    assert story_cut.row_step(60) == 4
