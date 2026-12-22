"""Tests for src/i18n — language detection, switch detection, session locking."""
import pytest

from src.i18n import LangManager, LangSession

_manager = LangManager(template_dir="/tmp/_i18n_test_void", default_lang="en")


class TestDetectLanguage:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Olá, bom dia!", "pt"),
            ("Olá, gostaria de saber o status do meu pedido #12345", "pt"),
            ("Por favor, me ajude com isso", "pt"),
            ("Muito obrigado pela ajuda", "pt"),
            ("Hello, how are you?", "en"),
            ("Hi, I'd like to check the status of my order please", "en"),
            ("Thank you very much for your help", "en"),
            ("I want to return a product I bought last week", "en"),
            ("你好，请问有什么可以帮助的？", "zh"),
            ("我想查询我的订单状态", "zh"),
            ("こんにちは、お願いします", "ja"),
            ("注文の状況を確認したいです", "ja"),
            ("Hola, buenos días!", "es"),
            ("Hola, quisiera saber el estado de mi pedido por favor", "es"),
            ("Muchas gracias por su ayuda", "es"),
            ("Olá, hello, tudo bem? obrigado", "pt"),
            ("", "en"),
            ("   ", "en"),
            ("xyzxyz klingon qwerty", "en"),
            ("Olá", "pt"),
        ],
    )
    def test_detect_language(self, text: str, expected: str):
        assert _manager.detect_language(text) == expected


class TestLanguageSwitch:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Fale português", (True, "pt")),
            ("Falar em português", (True, "pt")),
            ("Mudar para português", (True, "pt")),
            ("Speak English", (True, "en")),
            ("Please reply in English", (True, "en")),
            ("Switch to English please", (True, "en")),
            ("Can you speak English?", (True, "en")),
            ("说中文", (True, "zh")),
            ("请用中文回答", (True, "zh")),
            ("日本語で話してください", (True, "ja")),
            ("にほんごでお願いします", (True, "ja")),
            ("Habla español por favor", (True, "es")),
            ("Cambiar a español", (True, "es")),
            ("Responda en español", (True, "es")),
            ("FALE PORTUGUÊS", (True, "pt")),
            ("Speak english", (True, "en")),
            ("Olá, tudo bem?", (False, "")),
            ("Hello, how are you?", (False, "")),
            ("Do you have this in English?", (True, "en")),
            ("Quero saber meu pedido", (False, "")),
            ("Obrigado", (False, "")),
            ("", (False, "")),
            ("asdf qwerty 12345", (False, "")),
        ],
    )
    def test_is_language_switch(self, text: str, expected: tuple[bool, str]):
        assert _manager.is_language_switch(text) == expected


class TestLangSession:
    def setup_method(self):
        """Fresh session before every test."""
        self.s = LangSession(_manager, default_lang="en", window_size=3)

    # --- Window not yet full → not locked ---

    def test_first_message_not_locked(self):
        lang, locked = self.s.advance("alice", "Olá, tudo bem?")
        assert lang == "pt"
        assert locked is False

    def test_second_message_still_not_locked(self):
        self.s.advance("alice", "Olá")
        lang, locked = self.s.advance("alice", "Tudo bem, obrigado")
        assert lang == "pt"
        assert locked is False

    # --- Three messages → locked ---

    def test_three_pt_messages_locks_to_pt(self):
        self.s.advance("alice", "Olá")
        self.s.advance("alice", "Tudo bem?")
        lang, locked = self.s.advance("alice", "Obrigado")
        assert lang == "pt"
        assert locked is True

    def test_three_en_messages_locks_to_en(self):
        self.s.advance("bob", "Hello")
        self.s.advance("bob", "How are you?")
        lang, locked = self.s.advance("bob", "Thanks!")
        assert lang == "en"
        assert locked is True

    def test_after_lock_fast_path_returns_locked(self):
        self.s.advance("carla", "Hola")
        self.s.advance("carla", "Buenos días")
        self.s.advance("carla", "Gracias")
        # Fourth message — fast path, should still be locked
        lang, locked = self.s.advance("carla", "Muchas gracias")
        assert lang == "es"
        assert locked is True

    # --- Majority wins with mixed languages ---

    def test_mixed_2_pt_1_en_locks_to_pt(self):
        self.s.advance("david", "Olá")
        self.s.advance("david", "Hello")
        lang, locked = self.s.advance("david", "Obrigado")
        assert lang == "pt"
        assert locked is True

    # --- Explicit switch overrides during window ---

    def test_switch_on_first_message_immediate_lock(self):
        lang, locked = self.s.advance("eva", "Fale português")
        assert lang == "pt"
        assert locked is True

    def test_switch_on_second_message_overrides_window(self):
        self.s.advance("eva", "Hello")
        lang, locked = self.s.advance("eva", "Fale português")
        assert lang == "pt"
        assert locked is True

    # --- Explicit switch after lock changes language ---

    def test_switch_after_lock_changes_lang(self):
        self.s.advance("frank", "Hello")
        self.s.advance("frank", "How are you?")
        self.s.advance("frank", "Thanks!")          # → locked to en
        lang, locked = self.s.advance("frank", "Fale português")  # switch
        assert lang == "pt"
        assert locked is True

    def test_switch_english_after_pt_lock(self):
        self.s.advance("grace", "Olá")
        self.s.advance("grace", "Tudo bem?")
        self.s.advance("grace", "Obrigado")         # → locked to pt
        lang, locked = self.s.advance("grace", "Speak English")
        assert lang == "en"
        assert locked is True

    # --- Sender isolation ---

    def test_different_senders_independent(self):
        # alice speaks Portuguese
        self.s.advance("alice", "Olá")
        self.s.advance("alice", "Tudo bem?")
        lang_a, locked_a = self.s.advance("alice", "Obrigado")
        assert lang_a == "pt"
        assert locked_a is True

        # bob speaks English — should start fresh
        lang_b, locked_b = self.s.advance("bob", "Hello")
        assert lang_b == "en"
        assert locked_b is False  # bob's window just started

    # --- Session management ---

    def test_reset_clears_state(self):
        self.s.advance("hank", "Olá")
        self.s.advance("hank", "Tudo bem?")
        self.s.advance("hank", "Obrigado")
        assert self.s.is_locked("hank") is True

        self.s.reset("hank")
        assert self.s.is_locked("hank") is False

    def test_reset_starts_new_window(self):
        self.s.advance("hank", "Olá")
        self.s.advance("hank", "Tudo bem?")
        self.s.advance("hank", "Obrigado")
        self.s.reset("hank")

        # Now hank starts fresh with English
        lang, locked = self.s.advance("hank", "Hello")
        assert lang == "en"
        assert locked is False

    def test_reset_all(self):
        self.s.advance("a", "Olá")
        self.s.advance("a", "Tudo bem?")
        self.s.advance("a", "Obrigado")
        self.s.advance("b", "Hello")
        self.s.advance("b", "Thanks")
        self.s.advance("b", "Please")

        self.s.reset_all()
        assert self.s.is_locked("a") is False
        assert self.s.is_locked("b") is False

    # --- Helper accessors ---

    def test_get_lang_before_any_message(self):
        assert self.s.get_lang("unknown") == "en"

    def test_get_lang_after_messages(self):
        self.s.advance("ivan", "Olá")
        assert self.s.get_lang("ivan") == "pt"

    def test_is_locked_before_messages(self):
        assert self.s.is_locked("nobody") is False
