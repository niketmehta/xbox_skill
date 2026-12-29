"""Offline transport checks: no real gateway, account, or messages are used."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import notifications


OWNER = '+15555550123'


class GatewayRpcNotificationTests(unittest.TestCase):
    def service(self, **changes):
        values = dict(OPENCLAW_ENABLED=True, OPENCLAW_WHATSAPP_TARGET=OWNER,
            OPENCLAW_ALLOWED_TARGETS=[OWNER], OPENCLAW_CHANNEL='whatsapp',
            OPENCLAW_CLI='mock-openclaw', OPENCLAW_ACCOUNT='default',
            OPENCLAW_TIMEOUT_SECONDS=45, OPENCLAW_HANDSHAKE_TIMEOUT_MS=120000,
            OPENCLAW_SEND_ATTEMPTS=1, OPENCLAW_AUTO_RESTART=False,
            OPENCLAW_RETRY_AMBIGUOUS_SENDS=False, OPENCLAW_USE_GATEWAY_RPC=True,
            OPENCLAW_RPC_TIMEOUT_MS=120000)
        values.update(changes)
        with patch.object(notifications, 'Config', return_value=SimpleNamespace(**values)):
            service = notifications.NotificationService()
        return service

    @staticmethod
    def result(body=None, code=0, error=''):
        return SimpleNamespace(returncode=code, stdout=json.dumps(body) if body is not None else '', stderr=error)

    def setUp(self):
        logger = patch.object(notifications.logger, 'error')
        logger.start()
        self.addCleanup(logger.stop)

    def test_supported_rpc_schema_timeout_owner_and_acknowledged_id(self):
        service = self.service()
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
                patch.object(service, '_run_openclaw_command', return_value=self.result(
                    {'runId':'run', 'messageId':'confirmed-message', 'channel':'whatsapp'})) as command:
            self.assertTrue(service.send_openclaw_whatsapp('Recorded paper decisions', delivery_key='research:run'))
        args = command.call_args.args[0]
        self.assertEqual(args[:4], ['mock-openclaw','gateway','call','send'])
        self.assertEqual(args[args.index('--timeout')+1], '120000')
        payload = json.loads(args[args.index('--params')+1])
        self.assertEqual(payload['to'], OWNER)
        self.assertEqual(payload['channel'], 'whatsapp')
        self.assertEqual(payload['accountId'], 'default')
        self.assertEqual(payload['message'], 'Recorded paper decisions')
        self.assertEqual(len(payload['idempotencyKey']), 64)
        self.assertEqual(service.get_last_delivery_outcome(), 'delivered')
        self.assertEqual(service.get_last_delivery_id(), 'confirmed-message')
        self.assertGreaterEqual(service._openclaw_process_timeout(45), 150)

    def test_retries_and_restart_calls_reuse_stable_id_without_sending_twice_in_code(self):
        service = self.service(OPENCLAW_SEND_ATTEMPTS=2)
        first = self.result(code=1, error='ECONNREFUSED')
        second = self.result({'messageId':'confirmed','channel':'whatsapp'})
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
                patch.object(service, '_run_openclaw_command', side_effect=[first,second,second]) as command, \
                patch.object(notifications.time, 'sleep'):
            self.assertTrue(service.send_openclaw_whatsapp('Same immutable receipt', delivery_key='stable'))
            self.assertTrue(service.send_openclaw_whatsapp('Same immutable receipt', delivery_key='stable'))
        keys = [json.loads(call.args[0][call.args[0].index('--params')+1])['idempotencyKey']
                for call in command.call_args_list]
        self.assertEqual(len(set(keys)), 1)

    def test_unconfirmed_response_is_uncertain_and_never_falls_back_to_another_send(self):
        invalid = ({}, {'ok':False,'result':{'messageId':'not-confirmed'}},
                   {'channel':'telegram','messageId':'wrong-channel'}, {'messageId':''},
                   {'error':{'message':'failure'},'payload':{'messageId':'not-confirmed'}},
                   {'messageId':True}, {'ok':0,'messageId':'not-confirmed'})
        for payload in invalid:
            with self.subTest(payload=payload):
                service = self.service(OPENCLAW_SEND_ATTEMPTS=4, OPENCLAW_AUTO_RESTART=True)
                with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
                        patch.object(service, '_run_openclaw_command', return_value=self.result(payload)) as command, \
                        patch.object(service, '_restart_openclaw_gateway') as restart:
                    self.assertFalse(service.send_openclaw_whatsapp('Immutable receipt', delivery_key='stable'))
                self.assertEqual(command.call_count, 1)
                restart.assert_not_called()
                self.assertEqual(service.get_last_delivery_outcome(), 'uncertain')
                self.assertIsNone(service.get_last_delivery_id())

    def test_ambiguous_timeout_does_not_restart_or_retry_when_disabled(self):
        service = self.service(OPENCLAW_SEND_ATTEMPTS=4, OPENCLAW_AUTO_RESTART=True)
        with patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
                patch.object(service, '_run_openclaw_command', return_value=self.result(
                    code=1,error='GatewayTransportError: gateway timeout after 120000ms')) as command, \
                patch.object(service, '_restart_openclaw_gateway') as restart:
            self.assertFalse(service.send_openclaw_whatsapp('Immutable receipt'))
        self.assertEqual(command.call_count, 1)
        restart.assert_not_called()
        self.assertEqual(service.get_last_delivery_outcome(), 'uncertain')

    def test_rpc_cannot_widen_owner_channel_or_allowlist(self):
        for changes, target in (({}, '+15555550124'), ({}, 'broadcast'),
                                ({'OPENCLAW_CHANNEL':'telegram'}, None),
                                ({'OPENCLAW_ALLOWED_TARGETS':[OWNER,'+15555550124']}, None)):
            with self.subTest(changes=changes,target=target):
                service = self.service(**changes)
                with patch.object(service, '_resolve_openclaw_command_prefix') as resolve:
                    self.assertFalse(service.send_openclaw_whatsapp('Offline check', target=target))
                resolve.assert_not_called()
                self.assertEqual(service.get_last_delivery_outcome(), 'not_sent')

    def test_invalid_timeout_or_delivery_key_cannot_start_cli(self):
        for timeout in (0, -1, 10000, 300001, True, 'invalid'):
            service = self.service(OPENCLAW_RPC_TIMEOUT_MS=timeout)
            with self.subTest(timeout=timeout), \
                    patch.object(service, '_resolve_openclaw_command_prefix', return_value=['mock-openclaw']), \
                    patch.object(service, '_run_openclaw_command') as command:
                self.assertFalse(service.send_openclaw_whatsapp('Offline check'))
                command.assert_not_called()
        for key in ('', [], 4, 'x'*513):
            service = self.service()
            with self.subTest(key=key), patch.object(service, '_resolve_openclaw_command_prefix') as resolve:
                self.assertFalse(service.send_openclaw_whatsapp('Offline check', delivery_key=key))
                resolve.assert_not_called()

    def test_receipt_parser_handles_cli_prefix_without_accepting_nested_error_ids(self):
        self.assertEqual(notifications.NotificationService._rpc_receipt(
            'Plugin ready\n{"messageId":"confirmed","channel":"whatsapp"}\n'), 'confirmed')
        self.assertEqual(notifications.NotificationService._rpc_receipt(
            '{"ok":true,"payload":{"messageId":"confirmed"}}'), 'confirmed')
        self.assertIsNone(notifications.NotificationService._rpc_receipt(
            '{"ok":false,"payload":{"messageId":"not-confirmed"}}'))


if __name__ == '__main__':
    unittest.main()
