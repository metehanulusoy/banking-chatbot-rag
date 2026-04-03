"""
Guardrails Module for Banking Chatbot
Prevents hallucination, detects out-of-scope queries, and ensures compliance.
"""

from typing import Optional


class BankingGuardrails:
    """
    Safety and compliance checks for banking chatbot responses.
    Implements BDDK-aligned content filtering.
    """

    # Topics the chatbot should NOT answer (redirect to human)
    OUT_OF_SCOPE_KEYWORDS = {
        "yatirim_tavsiyesi": ["hangi hisseyi alayım", "borsa tavsiyesi", "yatırım önerisi", "hangi fonu"],
        "hukuki": ["dava", "mahkeme", "avukat", "icra", "haciz"],
        "sikayet": ["şikayet", "müdür", "dava açacağım", "tüketici hakları"],
        "kisisel_bilgi": ["tc kimlik numaram", "şifrem", "parola", "kart numaram"],
    }

    # Required disclaimers
    RATE_DISCLAIMER = "Not: Faiz oranları piyasa koşullarına göre değişiklik gösterebilir. Güncel oranlar için mobil uygulamayı veya internet şubesini kontrol ediniz."
    FEE_DISCLAIMER = "Not: Ücret ve komisyonlar dönemsel olarak güncellenebilir. Detaylı bilgi için güncel ücret tarifesini inceleyiniz."

    def __init__(self, min_confidence: float = 0.3):
        self.min_confidence = min_confidence

    def check_out_of_scope(self, query: str) -> Optional[str]:
        """
        Check if the query is out of scope for the chatbot.
        Returns redirect message if out of scope, None if in scope.
        """
        query_lower = query.lower()

        for category, keywords in self.OUT_OF_SCOPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query_lower:
                    return self._get_redirect_message(category)

        return None

    def _get_redirect_message(self, category: str) -> str:
        messages = {
            "yatirim_tavsiyesi": (
                "Yatırım danışmanlığı hizmeti vermemekteyim. Yatırım kararlarınız için "
                "lütfen bankanızın yatırım danışmanı ile görüşünüz veya şubenize başvurunuz."
            ),
            "hukuki": (
                "Hukuki konularda bilgi veremem. Lütfen bankanızın hukuk departmanı ile "
                "iletişime geçiniz veya bir avukata danışınız."
            ),
            "sikayet": (
                "Şikayetinizi en iyi şekilde değerlendirebilmemiz için lütfen 444 0 XXX "
                "müşteri hizmetleri hattımızı arayınız veya şubemize başvurunuz."
            ),
            "kisisel_bilgi": (
                "Güvenliğiniz için kişisel bilgilerinizi (TC kimlik, şifre, kart numarası) "
                "bu kanal üzerinden paylaşmayınız. Hesap işlemleri için internet şubesi "
                "veya mobil uygulamayı kullanınız."
            ),
        }
        return messages.get(category, "Bu konuda size yardımcı olamıyorum. Lütfen müşteri hizmetlerini arayınız.")

    def check_confidence(self, confidence: float) -> Optional[str]:
        """Check if the response confidence is sufficient."""
        if confidence < self.min_confidence:
            return (
                "Bu soruya yeterli güvenilirlikte bir yanıt veremiyorum. "
                "Daha doğru bilgi için lütfen 444 0 XXX müşteri hizmetleri "
                "hattımızı arayınız veya en yakın şubemize başvurunuz."
            )
        return None

    def add_disclaimers(self, answer: str, query: str) -> str:
        """Add regulatory disclaimers where needed."""
        query_lower = query.lower()

        if any(word in query_lower for word in ["faiz", "oran", "getiri", "vade"]):
            answer += f"\n\n{self.RATE_DISCLAIMER}"

        if any(word in query_lower for word in ["ücret", "komisyon", "masraf", "fiyat"]):
            answer += f"\n\n{self.FEE_DISCLAIMER}"

        return answer

    def sanitize_response(self, answer: str) -> str:
        """Remove any accidentally included sensitive information."""
        import re
        # Remove anything that looks like a TC kimlik number
        answer = re.sub(r'\b\d{11}\b', '[MASKED]', answer)
        # Remove anything that looks like a card number
        answer = re.sub(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', '[MASKED]', answer)
        return answer
