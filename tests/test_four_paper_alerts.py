from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from four_paper_alerts import deliver_rotation_alerts, initialize_rotation_outbox, queue_rotation_alert


OWNER = '+15555550123'
NOW = datetime(2027, 2, 1, 22, 0, tzinfo=timezone.utc)
DAY = '2027-02-01'
TRADES = {'open_trades': [{'symbol': 'GLD', 'action': 'BUY', 'open_notional': 6200.25, 'cost': 3.1},
                          {'symbol': 'SGOV', 'action': 'SELL', 'open_notional': 6206.45, 'cost': 3.1}],
          'positions': {'SGOV': 6250.0, 'GLD': 6250.0}, 'equity': 12500.0}


class RotationAlertTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'trial.db'
        self.config = SimpleNamespace(OPENCLAW_ENABLED=True, OPENCLAW_CHANNEL='whatsapp',
                                      OPENCLAW_USE_GATEWAY_RPC=True, OPENCLAW_WHATSAPP_TARGET=OWNER,
                                      OPENCLAW_ALLOWED_TARGETS=[OWNER], PAPER_RESEARCH_DELIVERY_RETRY_SECONDS=120)
        self.gateway = Mock()
        self.gateway.send_openclaw_whatsapp.return_value = True
        self.gateway.get_last_delivery_outcome.return_value = 'delivered'
        self.gateway.get_last_delivery_id.return_value = 'confirmed-in-test'
        with closing(sqlite3.connect(self.path)) as db, db:
            initialize_rotation_outbox(db)

    def queue(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            return queue_rotation_alert(db, DAY, TRADES, {'SGOV': 12500.0}, now=NOW)

    def deliver(self, now=NOW):
        return deliver_rotation_alerts(self.path, self.config, self.gateway, now=now)

    def test_receipt_is_transactional_and_idempotent(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('BEGIN IMMEDIATE')
            self.assertTrue(queue_rotation_alert(db, DAY, TRADES, now=NOW))
            db.rollback()
        self.assertFalse(self.deliver())
        self.assertTrue(self.queue())
        self.assertFalse(self.queue())
        self.assertEqual(self.deliver(), [{'execution_date': DAY, 'attempt_count': 1, 'status': 'DELIVERED'}])
        self.assertFalse(self.deliver(NOW + timedelta(minutes=3)))
        self.gateway.send_openclaw_whatsapp.assert_called_once()
        message, = self.gateway.send_openclaw_whatsapp.call_args.args
        self.assertIn('PAPER CROSS-ASSET ROTATION REBALANCED', message)
        self.assertLess(message.index('SELL SGOV $6,206.45'), message.index('BUY GLD $6,200.25'))
        self.assertIn('GLD 50.0%, SGOV 50.0%', message)
        self.assertIn('Modeled trading costs $6.20', message)
        self.assertEqual(self.gateway.send_openclaw_whatsapp.call_args.kwargs,
                         {'target': OWNER, 'delivery_key': 'four-paper-rotation:'+DAY})
        with closing(sqlite3.connect(self.path)) as db:
            receipt, = db.execute('SELECT acknowledgement_hash FROM four_paper_rotation_outbox').fetchone()
            self.assertEqual(receipt, hashlib.sha256(b'confirmed-in-test').hexdigest())

    def test_definite_no_delivery_retries_same_body_and_key(self):
        self.assertTrue(self.queue())
        self.gateway.send_openclaw_whatsapp.return_value = False
        self.gateway.get_last_delivery_outcome.return_value = 'not_sent'
        self.assertEqual(self.deliver()[0]['status'], 'PENDING')
        self.assertFalse(self.deliver(NOW + timedelta(seconds=119)))
        self.gateway.send_openclaw_whatsapp.return_value = True
        self.gateway.get_last_delivery_outcome.return_value = 'delivered'
        self.assertEqual(self.deliver(NOW + timedelta(minutes=2)),
                         [{'execution_date': DAY, 'attempt_count': 2, 'status': 'DELIVERED'}])
        first, second = self.gateway.send_openclaw_whatsapp.call_args_list
        self.assertEqual(first, second)

    def test_success_without_gateway_id_is_held(self):
        self.assertTrue(self.queue())
        self.gateway.get_last_delivery_id.return_value = None
        self.assertEqual(self.deliver()[0]['status'], 'UNCERTAIN')
        self.assertFalse(self.deliver(NOW + timedelta(days=1)))
        self.gateway.send_openclaw_whatsapp.assert_called_once()

    def test_transport_exception_is_held(self):
        self.assertTrue(self.queue())
        self.gateway.send_openclaw_whatsapp.side_effect = TimeoutError
        self.assertEqual(self.deliver()[0]['status'], 'UNCERTAIN')
        self.assertFalse(self.deliver(NOW + timedelta(days=1)))
        self.gateway.send_openclaw_whatsapp.assert_called_once()

    def test_restarting_after_a_handoff_does_not_repeat_the_send(self):
        self.assertTrue(self.queue())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE four_paper_rotation_outbox SET status='SENDING',lease_owner='older-worker',lease_until=?",
                       ((NOW + timedelta(minutes=15)).isoformat(),))
        self.assertFalse(self.deliver(NOW + timedelta(minutes=5)))
        self.assertFalse(self.deliver(NOW + timedelta(minutes=16)))
        self.gateway.send_openclaw_whatsapp.assert_not_called()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT status FROM four_paper_rotation_outbox').fetchone(), ('UNCERTAIN',))

    def test_wrong_channel_and_recipient_policy_never_send(self):
        self.assertTrue(self.queue())
        for updates in ({'OPENCLAW_WHATSAPP_TARGET': 'broadcast'}, {'OPENCLAW_ALLOWED_TARGETS': [OWNER, OWNER]},
                        {'OPENCLAW_ALLOWED_TARGETS': ['+15555550124']}, {'OPENCLAW_CHANNEL': 'telegram'},
                        {'OPENCLAW_USE_GATEWAY_RPC': False}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                configuration = vars(self.config) | updates
                deliver_rotation_alerts(self.path, SimpleNamespace(**configuration), self.gateway, now=NOW)
        self.gateway.send_openclaw_whatsapp.assert_not_called()

    def test_no_trade_and_disabled_gateway_do_not_send(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertFalse(queue_rotation_alert(db, DAY, {'open_trades': []}, now=NOW))
        self.assertFalse(self.deliver())
        self.assertTrue(self.queue())
        self.config.OPENCLAW_ENABLED = False
        self.assertFalse(self.deliver())
        self.gateway.send_openclaw_whatsapp.assert_not_called()


if __name__ == '__main__':
    unittest.main()
