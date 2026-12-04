from datetime import datetime

from components import footer


def test_footer_uses_current_year_and_owner():
    text = footer.copyright_text()
    assert str(datetime.now().year) in text and "ALANKAR JANAWALEKAR" in text
