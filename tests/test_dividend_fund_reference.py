import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from dividend_fund_reference import fund_reference


NOW = datetime(2027, 3, 26, 17, tzinfo=timezone.utc)
EVENT = {
    'symbol': 'SCHD', 'id': 'c83793b5-c76e-49a5-9624-919c07b6cf54',
    'ex_date': '2027-03-24', 'payable_date': '2027-03-29', 'rate': .29,
    'currency': 'USD', 'foreign': False, 'special': False,
}
CREDENTIALS = SimpleNamespace(ALPACA_API_KEY='test-key', ALPACA_SECRET_KEY='test-secret')


class DividendFundReferenceTests(unittest.TestCase):
    def setUp(self):
        cache = patch('dividend_fund_reference._cached_actions', None)
        cache.start()
        self.addCleanup(cache.stop)

    def test_reviewed_sponsor_amounts_and_dates(self):
        baseline = fund_reference(NOW)
        self.assertEqual(baseline['market_data']['status'], 'sponsor_only')
        self.assertEqual(baseline['funds']['SCHD']['last_four_income_per_share'], 1.0557)
        self.assertEqual(baseline['funds']['DGRO']['last_four_income_per_share'], 1.575441)
        self.assertEqual(baseline['funds']['SCHD']['latest_distribution']['pay_date'], '2026-12-14')
        self.assertEqual(baseline['funds']['DGRO']['latest_distribution']['ex_date'], '2026-12-15')

    def test_reference_does_not_backdate_verification(self):
        with patch('dividend_fund_reference.requests.get') as request:
            baseline = fund_reference(datetime(2026, 12, 29, 22, tzinfo=timezone.utc), CREDENTIALS)
        request.assert_not_called()
        self.assertIsNone(baseline['as_of'])
        self.assertFalse(baseline['funds']['SCHD']['events'])

    def test_complete_cash_action_is_verified_and_cached(self):
        response = Mock()
        response.json.return_value = {'corporate_actions': {'cash_dividends': [EVENT, EVENT,
            {**EVENT, 'currency': 'CAD'}, {**EVENT, 'rate': -1}, {**EVENT, 'payable_date': None},
            {**EVENT, 'sub_type': 'return_of_capital'}]}}
        with patch('dividend_fund_reference.requests.get', return_value=response) as get:
            report = fund_reference(NOW, CREDENTIALS)
            later = fund_reference(NOW + timedelta(minutes=2), CREDENTIALS)
        get.assert_called_once()
        self.assertFalse(get.call_args.kwargs['allow_redirects'])
        fund = report['funds']['SCHD']
        self.assertEqual(len(fund['events']), 5)
        self.assertEqual(fund['latest_distribution'], later['funds']['SCHD']['latest_distribution'])
        self.assertEqual(fund['last_four_income_per_share'], 1.0557)
        self.assertEqual(fund['latest_distribution']['declared_at'], NOW.isoformat())
        self.assertEqual(fund['latest_distribution']['source_kind'], 'alpaca_corporate_action')
        self.assertEqual(fund['latest_distribution']['tax_character'], 'unclassified')

    def test_market_failure_retains_sponsor_and_retries_quickly(self):
        with patch('dividend_fund_reference.requests.get', side_effect=requests.Timeout) as get:
            report = fund_reference(NOW, CREDENTIALS)
            fund_reference(NOW + timedelta(minutes=1), CREDENTIALS)
            fund_reference(NOW + timedelta(minutes=6), CREDENTIALS)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(report['market_data']['status'], 'unavailable')
        self.assertEqual(len(report['funds']['DGRO']['events']), 4)

    def test_disputed_unreviewed_event_cannot_create_income(self):
        response = Mock()
        response.json.return_value = {'corporate_actions': {'cash_dividends': [EVENT, {**EVENT, 'rate': .51}]}}
        with patch('dividend_fund_reference.requests.get', return_value=response):
            report = fund_reference(NOW, CREDENTIALS)
        self.assertEqual(report['market_data']['status'], 'partial')
        self.assertNotIn(EVENT['ex_date'], {event['ex_date'] for event in report['funds']['SCHD']['events']})


if __name__ == '__main__':
    unittest.main()
