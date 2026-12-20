"""Reviewed USD dividend facts, checked 2026-12-20; not an automatic news feed.

Amounts are latest regular per-share cash rates, not guaranteed future income.
Declaration dates without a release time use midnight UTC as a date-only storage
normalization. Events require an explicitly published ex-date and pay-date; a
record date is never silently substituted for an ex-date. Missing events need
further verification and cannot generate paper dividend receipts.
"""

from copy import deepcopy


_STOCKS = {
    'O': {
        'regular_amount': .2745, 'payments_per_year': 12,
        'declared_at': '2026-12-08T00:00:00+00:00',
        'source_url': 'https://www.realtyincome.com/sites/realty-income/files/realty-income/press-releases/12%2008%2026%20138th%20Common%20Stock%20Monthly%20Dividend%20Increase%20Declared%20by%20Realty%20Income.pdf',
        'record_date': '2026-12-31', 'announced_pay_date': '2027-01-15',
        'ex_date_verified': False, 'events': [],
    },
    'ADC': {
        'regular_amount': .271, 'payments_per_year': 12,
        'declared_at': '2026-12-10T00:00:00+00:00',
        'source_url': 'https://investors.agreerealty.com/press-releases/press-releases-details/2026/Agree-Realty-Declares-Monthly-Common-and-Preferred-Dividends-8324f85ff/default.aspx',
        'record_date': '2026-12-31', 'announced_pay_date': '2027-01-15',
        'ex_date_verified': False, 'events': [],
    },
    'MAIN': {
        'regular_amount': .27, 'payments_per_year': 12,
        'declared_at': '2026-11-02T00:00:00+00:00',
        'source_url': 'https://www.mainstcapital.com/investors/sec-filings/all-sec-filings/content/0001396440-26-000142/main-q32026xdividendprxexx.htm',
        'ex_date_verified': True,
        'events': [
            {'ex_date': '2027-01-08', 'pay_date': '2027-01-15'},
            {'ex_date': '2027-02-05', 'pay_date': '2027-02-12'},
            {'ex_date': '2027-03-08', 'pay_date': '2027-03-15'},
        ],
    },
    'ARCC': {
        'regular_amount': .48, 'payments_per_year': 4,
        'declared_at': '2026-10-27T00:00:00+00:00',
        'source_url': 'https://www.sec.gov/Archives/edgar/data/1287750/000162828026067382/arcc-20261027.htm',
        # December 29's record date was December 15: no new December 21 holding
        # can earn it. The next quarterly payment has not been extrapolated.
        'ex_date_verified': False, 'events': [],
    },
    'VZ': {
        'regular_amount': .7075, 'payments_per_year': 4,
        'declared_at': '2026-12-03T00:00:00+00:00',
        'source_url': 'https://www.verizon.com/about/news/verizon-declares-quarterly-dividend-december-3-2026',
        'ex_date_verified': True,
        'events': [{'ex_date': '2027-01-08', 'pay_date': '2027-02-01',
                    'source_url': 'https://www.verizon.com/about/investors/feed/dividend-history'}],
    },
    'XOM': {
        'regular_amount': 1.07, 'payments_per_year': 4,
        'declared_at': '2026-10-30T00:00:00+00:00',
        'source_url': 'https://investor.exxonmobil.com/company-information/press-releases/detail/1213/exxonmobil-announces-third-quarter-2026-results',
        'ex_date_verified': False, 'events': [],
    },
    'DUK': {
        'regular_amount': 1.085, 'payments_per_year': 4,
        'declared_at': '2026-10-01T00:00:00+00:00',
        'source_url': 'https://investors.duke-energy.com/news/news-details/2026/Duke-Energy-announces-dividend-payments-to-shareholders-35b83752a/default.aspx',
        'ex_date_verified': False, 'events': [],
    },
    'JNJ': {
        'regular_amount': 1.34, 'payments_per_year': 4,
        'declared_at': '2026-10-13T00:00:00+00:00',
        'source_url': 'https://www.jnj.com/media-center/press-releases/johnson-johnson-announces-quarterly-dividend-for-fourth-quarter-2026',
        'ex_date_verified': False, 'events': [],
    },
    'PG': {
        'regular_amount': 1.0885, 'payments_per_year': 4,
        'declared_at': '2026-10-13T00:00:00+00:00',
        'source_url': 'https://www.sec.gov/Archives/edgar/data/80424/000008042426000214/pg-20261013.htm',
        'ex_date_verified': False, 'events': [],
    },
    'KO': {
        'regular_amount': .53, 'payments_per_year': 4,
        'declared_at': '2026-10-15T00:00:00+00:00',
        'source_url': 'https://www.coca-colacompany.com/media-center/coca-cola-declares-quarterly-dividend',
        'ex_date_verified': False, 'events': [],
    },
}


def load_reference():
    """Return a fresh reviewed snapshot; no fetches, orders, or ledger writes."""
    stocks = deepcopy(_STOCKS)
    for item in stocks.values():
        item.update(currency='USD', timestamp_precision='declaration_date',
                    tax_character='unclassified')
        for event in item['events']:
            event.update(amount_per_share=item['regular_amount'],
                         payments_per_year=item['payments_per_year'],
                         declared_at=item['declared_at'], kind='regular', currency='USD',
                         tax_character='unclassified')
            event.setdefault('source_url', item['source_url'])
    return {
        'as_of': '2026-12-20', 'stocks': stocks,
        'basis': 'Reviewed issuer facts; regular cash run-rates are not guaranteed future payments',
        'refresh_policy': 'Needs reviewed source updates; not an automatic news or financial-statement feed',
        'missing_verified_future_events': [symbol for symbol, item in stocks.items() if not item['events']],
    }
