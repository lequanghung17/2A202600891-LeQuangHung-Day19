from src.evaluation import check_required_keywords, is_abstention, normalize_answer


def test_keyword_scoring_ignores_case_and_accents():
    assert check_required_keywords("VinFast đạt US$511.6 million.", ["vinfast", "US$511.6 million"])


def test_abstention_detection():
    assert is_abstention("Không đủ thông tin trong corpus.")


def test_normalize_answer_removes_accents():
    assert "khong du thong tin" in normalize_answer("Không đủ thông tin")
