"""Dashboard copy uses each installation's configured paper funding and goal."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import app


class PortableDashboardTests(unittest.TestCase):
    def render(self, trading=25000, dividend=25000, goal=1000):
        settings = SimpleNamespace(SWING_CAMPAIGN_CAPITAL=trading,
                                   DIVIDEND_PORTFOLIO_CAPITAL=dividend,
                                   DIVIDEND_PORTFOLIO_GOAL_MONTHLY=goal)
        with patch.object(app, 'Config', return_value=settings), \
                patch.object(app, 'campaign_status', side_effect=AssertionError('Rendering must not touch a ledger')), \
                patch.object(app, 'DividendPortfolio', side_effect=AssertionError('Rendering must not fund a book')):
            response = app.app.test_client().get('/')
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    def test_custom_capitals_update_all_persistent_labels_and_income_arithmetic(self):
        html = self.render(trading=10000, dividend=50000)
        self.assertIn('GENERAL TRADING &middot; $10,000 paper capital', html)
        self.assertIn('DIVIDEND INCOME &middot; Separate $50,000 paper capital', html)
        self.assertIn('$60,000 starting capital across the two books', html)
        self.assertIn('excluded from their $60,000 starting capital', html)
        self.assertIn('A $1,000 monthly goal requires 24% annual cash yield', html)
        self.assertIn('Monthly average on $50,000', html)
        self.assertNotIn('$25,000', html)
        self.assertNotIn('48% annual cash yield', html)
        self.assertNotIn('$100,000', html)
        self.assertNotIn('December 31, 2027', html)

    def test_default_profile_keeps_two_twenty_five_thousand_dollar_books(self):
        html = self.render()
        self.assertIn('GENERAL TRADING &middot; $25,000 paper capital', html)
        self.assertIn('Separate $25,000 paper capital', html)
        self.assertIn('$50,000 starting capital across the two books', html)
        self.assertIn('A $1,000 monthly goal requires 48% annual cash yield', html)
        self.assertIn('Monthly average on $25,000', html)
        self.assertIn('Review the paper strategy', html)

    def test_monthly_goal_drives_both_required_yield_and_scenario_column(self):
        html = self.render(trading=10000, dividend=50000, goal=2000)
        self.assertIn('A $2,000 monthly goal requires 48% annual cash yield', html)
        self.assertIn('Capital for $2,000/month', html)
        self.assertNotIn('Capital for $1,000/month', html)

    def test_invalid_configuration_does_not_fabricate_default_funding(self):
        html = self.render(trading=float('nan'), dividend=0, goal=None)
        self.assertIn('GENERAL TRADING &middot; Unknown paper capital', html)
        self.assertIn('Unknown starting capital across the two books', html)
        self.assertIn('requires Unknown annual cash yield', html)
        self.assertNotIn('$25,000', html)
        self.assertNotIn('$50,000', html)


if __name__ == '__main__':
    unittest.main()
