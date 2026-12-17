import os
import logging
from openai import OpenAI
import base64
import numpy as np
from PIL import Image
import io
import time
import httpx
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)



def _resolve_dashscope_api_key():
    """
    Use only official DashScope key env var.
    """
    return os.environ.get("DASHSCOPE_API_KEY")


def encode_image(image):
    try:
        # 将numpy数组转换回PIL图像
        image = Image.fromarray(image[:, :, :3], mode='RGB')

        # 调整大小，最大边长不超过 1024，保持比例
        max_size = 1024
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size))

        # 将图像保存到字节流中，使用 JPEG 格式通常比 PNG 更小
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=85)

        # 将字节流编码为Base64
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        raise RuntimeError(f"Failed to convert image to base64: {e}")
  
class QwenVLM:
    """
    A specific implementation of a VLM using the Qwen API for image and text inference.
    """

    def __init__(self, model="qwen3-vl-plus", system_instruction=None):
        """
        Initialize the Qwen model with specified configuration.

        Parameters
        ----------
        model : str
            The model version to be used.
        system_instruction : str, optional
            System instructions for model behavior.
        """
        requested_model = str(model or "").strip()
        if "qwen" not in requested_model.lower():
            logging.warning(
                "QwenVLM received non-qwen model '%s'; forcing model='qwen3-vl-plus'.",
                requested_model,
            )
            requested_model = "qwen3-vl-plus"
        self.name = requested_model

        api_key = _resolve_dashscope_api_key()
        base_url = os.environ.get(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

        if (not api_key) or (api_key == "EMPTY"):
            raise RuntimeError(
                f"QwenVLM API key missing for model={self.name}. "
                "Please set DASHSCOPE_API_KEY."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(os.environ.get("DASHSCOPE_TIMEOUT", "90")),
            max_retries=int(os.environ.get("DASHSCOPE_MAX_RETRIES", "2")),
        )

        self.system_instruction = system_instruction

        self.spend = 0

    def _completion_with_retry(self, **kwargs):
        attempts = int(os.environ.get("DASHSCOPE_CALL_RETRIES", "3"))
        sleep_s = float(os.environ.get("DASHSCOPE_RETRY_SLEEP", "1.5"))
        last_error = None

        for i in range(attempts):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:
                last_error = e
                logging.error(f"QWEN API ERROR attempt {i + 1}/{attempts}: {e}")
                if i < attempts - 1:
                    time.sleep(sleep_s * (2 ** i))

        raise last_error

    def call_chat(self, image: list[np.array], text_prompt: str, max_tokens: int = 500):
        messages = []
        if self.system_instruction:
            messages.append({"role": "system", "content": self.system_instruction})

        user_content = [{"type": "text", "text": text_prompt}]
        if image and len(image) > 0:
            base64_image = encode_image(image[0])
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    },
                }
            )

        messages.append({"role": "user", "content": user_content})

        try:
            response = self._completion_with_retry(
                model=self.name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0,
                top_p=1,
                stream=False
            )
            self.spend += (response.usage.prompt_tokens + response.usage.completion_tokens)

        except Exception as e:
            print(f"QWEN API ERROR: {e}")
            return "QWEN API ERROR"
        return response.choices[0].message.content

    def call(self, image: list[np.array], text_prompt: str, max_tokens: int = 500):
        base64_image = encode_image(image[0])
        try:
            response = self._completion_with_retry(
                model=self.name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            },
                        ],
                    }
                ],
                max_tokens=max_tokens,
                temperature=0,
                top_p=1,
                stream=False
            )
            self.spend += (response.usage.prompt_tokens + response.usage.completion_tokens)
        except Exception as e:
            print(f"QWEN API ERROR: {e}")
            return "QWEN API ERROR"
        return response.choices[0].message.content

    def reset(self):
        """
        Reset the context state of the VLM agent.
        """
        pass

    def get_spend(self):
        """
        Retrieve the total spend on model usage.
        """
        return self.spend
