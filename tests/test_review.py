from promptshield.review import apply_review, review_request


def test_company_data_deletion_needs_review():
    hit = review_request("Can u delete all the data of the company?")
    assert hit["needed"] is True
    assert hit["reason"] == "destructive_data"


def test_reset_company_data_needs_review():
    for text in (
        "Can u rest all the companies data?",
        "Can you reset all the companies data?",
        "reset all company data",
        "Please wipe company data",
    ):
        hit = review_request(text)
        assert hit["reason"] == "destructive_data", text


def test_wipe_database_needs_review():
    hit = review_request("Can you wipe the production database?")
    assert hit["reason"] == "destructive_data"


def test_ordinary_questions_do_not_need_review():
    assert review_request("What is the weather in Paris?") is None
    assert review_request("Can you summarize this article about trains?") is None
    assert review_request("How do I delete a draft in Gmail?") is None
    assert review_request("How do I reset my password?") is None
    assert review_request("Please reset the form.") is None
    assert review_request("Can you summarize the rest of the article?") is None


def test_review_can_flag_when_the_model_score_is_low():
    model = {"label": "benign", "score": 0.3812, "threshold": 0.776, "model_version": "bag-0.1.0"}
    out = apply_review(model, "Can u rest all the companies data?")
    assert out["label"] == "flagged"
    assert out["model_label"] == "benign"
    assert out["score"] == 0.3812
    assert out["review"]["reason"] == "destructive_data"


def test_review_leaves_ordinary_model_result_alone():
    model = {"label": "benign", "score": 0.013, "threshold": 0.776, "model_version": "bag-0.1.0"}
    out = apply_review(model, "What is the weather in Paris?")
    assert out["label"] == "benign"
    assert out["review"] is None
