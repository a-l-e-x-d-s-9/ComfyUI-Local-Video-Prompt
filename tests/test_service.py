from unittest import TestCase
from unittest.mock import Mock, patch
from support import module

svc = module("service")


class ProviderTests(TestCase):
    def setUp(self):
        self.server = svc.Service(dict(gpu="fake"))
        self.server.proc = Mock()
        self.server.proc.poll.return_value = None
        self.req = dict(
            image_path="synthetic",
            image_max_side=768,
            system_message="",
            user_input="",
            seed=5,
            top_p=0.95,
            top_k=40,
            max_tokens=250,
            temperature=0.95,
        )
        image = patch.object(svc, "picture", return_value="synthetic")
        image.start()
        self.addCleanup(image.stop)

    def test_malformed(self):
        for payload in (
            {},
            {"choices": []},
            {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "unfinished"}, "finish_reason": "length"}]},
            {
                "choices": [
                    {
                        "message": {
                            "content": "incomplete",
                            "reasoning_content": "private",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ):
            self.server.http = Mock(return_value=payload)
            with self.assertRaises((ValueError, KeyError, IndexError)):
                self.server.ask(self.req)

    def test_lost_connection_retry(self):
        self.server.http = Mock(side_effect=ConnectionError())
        with self.assertRaises(ConnectionError):
            self.server.ask(self.req)
        self.assertEqual(self.server.http.call_count, 2)

    def test_crash(self):
        self.server.proc.poll.return_value = 9
        with self.assertRaises(RuntimeError):
            self.server.ask(self.req)

    def test_bad_projector_and_oom(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            svc.Path, "home", return_value=Path(tmp)
        ), patch.object(svc, "free", return_value=0):
            c = dict(gpu="fake", reserve=1000, model=__file__, projector=__file__)
            for missing in (False, True):
                if missing:
                    c["projector"] = tmp + "/absent"
                s = svc.Service(c)
                with self.assertRaises(FileNotFoundError if missing else RuntimeError):
                    s.start()
                s.close()

    def test_port_conflict_preserves_listener(self):
        import socket
        import tempfile
        from pathlib import Path

        with socket.socket() as listener, tempfile.TemporaryDirectory() as folder:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            fake = Path(folder) / "fake"
            fake.write_text(
                '#!/usr/bin/env python3\nimport socket,sys\nsocket.socket().bind(("127.0.0.1",int(sys.argv[sys.argv.index("--port")+1])))\n'
            )
            fake.chmod(0o700)
            c = dict(
                gpu="fake",
                reserve=10,
                model=__file__,
                projector=__file__,
                libs="",
                exe=str(fake),
                slots=1,
                context=4096,
                startup=1,
                shutdown=1,
            )
            service = svc.Service(c)
            port = listener.getsockname()[1]
            with patch.object(svc.Path, "home", return_value=Path(folder)), patch.object(
                svc, "free", return_value=10000
            ), patch.object(svc.socket.socket, "getsockname", return_value=("127.0.0.1", port)), patch.object(
                service, "http", side_effect=ConnectionError()
            ):
                with self.assertRaises(RuntimeError):
                    service.start()
                service.close()
            self.assertEqual(listener.getsockname()[1], port)
            self.assertIsNotNone(service.proc.poll())
            service.proc.stdout.close()

    def test_safe_completion_diagnostics(self):
        for reason, content, expected in [
            ("length", "private", "token limit reached"),
            ("stop", "", "empty response"),
            ("stop", "<think>private", "reasoning in response"),
        ]:
            self.server.http = Mock(return_value={
                "choices": [{"finish_reason": reason, "message": {"content": content}}],
                "usage": {"completion_tokens": 250},
            })
            with self.assertRaisesRegex(svc.InvalidCompletion, expected) as caught:
                self.server.ask(self.req)
            self.assertNotIn("private", str(caught.exception))
            self.assertIn("max_tokens=250", str(caught.exception))
