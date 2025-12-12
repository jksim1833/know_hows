from __future__ import annotations

from typing import Optional

import google.generativeai as genai

_configured_api_key: Optional[str] = None


def configure_gemini(api_key: str) -> None:
    """
    google.generativeai SDK 초기화.

    최신 SDK는 `genai.Client` 객체 대신 전역 설정 후
    `GenerativeModel`, `files.upload` 등을 직접 사용한다.
    """
    global _configured_api_key

    if not api_key:
        raise ValueError("Gemini API 키가 제공되지 않았습니다.")

    if _configured_api_key == api_key:
        return

    genai.configure(api_key=api_key)
    _configured_api_key = api_key


def create_gemini_model(api_key: str, model_name: str = "gemini-2.5-flash") -> genai.GenerativeModel:
    """
    주어진 모델명을 사용하는 `GenerativeModel` 인스턴스를 반환한다.
    여러 곳에서 동일한 모델을 사용할 수 있도록 configure 후 재사용한다.
    """
    configure_gemini(api_key)
    return genai.GenerativeModel(model_name)

