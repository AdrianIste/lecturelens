from lecturelens.citations import format_timestamp, youtube_url


def test_format_timestamp_under_one_hour():
    assert format_timestamp(1.81) == "0:01"
    assert format_timestamp(754.2) == "12:34"


def test_format_timestamp_with_hours():
    assert format_timestamp(4073) == "1:07:53"


def test_youtube_url_starts_at_the_given_second():
    assert youtube_url("nM3rTU927io", 136.7) == "https://www.youtube.com/watch?v=nM3rTU927io&t=136s"
