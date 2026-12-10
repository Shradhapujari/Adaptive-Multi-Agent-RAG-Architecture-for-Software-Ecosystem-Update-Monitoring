"""CISA files many Outlook rows under product "Office": CVE-2026-124194
(KEV, added 2026-11-10), the example Dr. Berhe sent, never counted for
"Is it safe to update Microsoft Outlook?", so the answer cited two older
advisories and said "Not enough evidence". The KEV description's subject
names Outlook, so the row is Outlook's once the owner's own name ("microsoft")
is not taken for the product, which would also make every Microsoft row
(Exchange, filed with product "Microsoft") an Outlook one."""
import decide


def kev(cve, product, desc, vendor="Microsoft"):
    return {"cve_id": cve, "source": "cisa_kev", "kev_vendor": vendor, "kev_product": product,
            "title": f"[CISA KEV] {desc[:40]} — {product}", "text": desc}


OFFICE_OUTLOOK = kev("CVE-2026-124194", "Office",
                     "Microsoft Office Outlook contains a missing user interaction for "
                     "potentially unsafe action vulnerability.")
OUTLOOK = kev("CVE-2023-35311", "Outlook",
              "Microsoft Outlook contains a security feature bypass vulnerability.")
EXCHANGE = kev("CVE-2026-42897", "Microsoft",
               "Microsoft Exchange Server contains a cross-site scripting vulnerability.")
WORD = kev("CVE-2026-1", "Office", "Microsoft Office Word contains a remote code execution vulnerability.")
OTHER_VENDOR = kev("CVE-2026-2", "Outlook Connector", "Acme Outlook Connector contains a flaw.",
                   vendor="Acme")


def test_outlook_rows_filed_under_office_are_outlooks():
    assert decide.kev_owns(OFFICE_OUTLOOK, ["microsoft outlook"])
    assert decide.kev_owns(OUTLOOK, ["microsoft outlook"])


def test_other_microsoft_rows_are_not_outlooks():
    assert not decide.kev_owns(EXCHANGE, ["microsoft outlook"])
    assert not decide.kev_owns(WORD, ["microsoft outlook"])


def test_another_vendor_is_not_microsoft_outlook():
    assert not decide.kev_owns(OTHER_VENDOR, ["microsoft outlook"])


def test_other_products_unchanged():
    assert not decide.kev_owns(OFFICE_OUTLOOK, ["windows"])
    assert not decide.kev_owns(OFFICE_OUTLOOK, ["edge"])
