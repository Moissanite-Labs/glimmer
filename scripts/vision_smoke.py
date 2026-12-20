"""Exact OCR smoke tests for final answers, with offline bitmap fixtures."""
import base64
from pathlib import Path
import re
import struct
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ("MG15-7429", "135802", "690427", "881034", "276190", "114758",
         "43-907", "32-608", "70-315", "090247", "000841", "586302")
PROMPT = "Read the code in the image. Return only the code, including leading zeros and hyphens."
# Seven five-bit rows per glyph.
FONT = np.array([
    [14,17,19,21,25,17,14], [4,12,4,4,4,4,14], [14,17,1,2,4,8,31],
    [30,1,1,14,1,1,30], [2,6,10,18,31,2,2], [31,16,16,30,1,1,30],
    [6,8,16,30,17,17,14], [31,1,2,4,8,8,8], [14,17,17,14,17,17,14],
    [14,17,17,15,1,2,12], [0,0,0,31,0,0,0],
], dtype=np.uint8)


def image(i):
    if i == 0:
        return (ROOT / "eval/data/heldout/images/held-00-text.png").read_bytes()
    glyphs = FONT[["0123456789-".index(c) for c in CASES[i]]]
    mask = (glyphs[..., None] >> np.arange(4, -1, -1)) & 1
    row = np.concatenate(np.pad(mask, ((0, 0), (0, 0), (1, 1))), axis=1)
    y, x = (1 + i % 3) * 4, 4 + (i % 4) * 3
    pixels = np.pad(row, ((y, 16-y), (x, 20-x)))
    pixels = pixels.repeat(10, axis=0).repeat(10, axis=1)
    gray = np.where(pixels, 20, 245).astype(np.uint8)
    if i in (4, 8, 11):
        gray = 255 - gray

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", *gray.shape[::-1], 8, 0, 0, 0, 0)
    raw = np.pad(gray, ((0, 0), (1, 0))).tobytes()
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def request(i):
    url = "data:image/png;base64," + base64.b64encode(image(i)).decode("ascii")
    return dict(temperature=0, seed=20261220, max_tokens=512,
                chat_template_kwargs={"reasoning_effort": "low"},
                messages=[dict(role="user", content=[
                    dict(type="text", text=PROMPT), dict(type="image_url", image_url=dict(url=url))])])


def final_text(response):
    choices = response["choices"]
    if type(choices) is not list or len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("missing, ambiguous or truncated answer")
    msg = choices[0]["message"]
    if msg["role"] != "assistant" or msg.get("tool_calls") or type(msg["content"]) is not str:
        raise ValueError("invalid answer")
    return msg["content"]


# Render inside a Jinja expression so the template's final whitespace trim
# preserves the space between "assistant" and "to=user".
FINAL_HEADER = " to=user<|message|>"
FINAL_IDS = [200022, 140680, 328, 76976, 200023]
MAX_NEW_TOKENS = 512


def direct_template(template):
    return template.rstrip() + "{{ '" + FINAL_HEADER + "' }}"


def generated_text(text):
    # The generation prompt already ends in <|start|>assistant.
    match = re.fullmatch(r"(?: to=(?:self|commentary)<\|message\|>(?:(?!<\|).)*<\|eom\|><\|start\|>assistant)*"
                         r" to=user<\|message\|>([^<]+)<\|eot\|>", text, re.S)
    if not match:
        raise ValueError(f"incomplete Muse final turn decoded={text!r}")
    return match[1]


def evaluate(answer):
    failed = [i for i, expected in enumerate(CASES) if answer(i) != expected]
    if failed or len(CASES) != 12:
        raise ValueError(f"OCR failed cases {failed}")
    return {"ocr_exact": 12}


def validate_records(records):
    if len(records) != 12 or len(CASES) != 12:
        raise ValueError("OCR requires all 12 cases")
    if any(type(value) is not str or not re.fullmatch(r"[A-Za-z0-9-]+", value)
           for value in records):
        raise ValueError("OCR has incomplete or invalid final turn")


def baseline_gate(records):
    validate_records(records)
    exact = sum(value == expected for value, expected in zip(records, CASES))
    if records[0] != CASES[0] or exact < 9:
        raise ValueError("BF16 OCR sanity gate failed")
    return exact


def paired_gate(bf16, quant):
    bf16_exact = baseline_gate(bf16)
    validate_records(quant)
    cases = [dict(index=i, expected=expected, bf16_parsed=b, quant_parsed=q,
                  bf16_exact=b == expected, quant_exact=q == expected, paired_match=b == q)
             for i, (expected, b, q) in enumerate(zip(CASES, bf16, quant))]
    result = dict(bf16_exact=bf16_exact, quant_exact=sum(r["quant_exact"] for r in cases),
                  paired_identical=sum(r["paired_match"] for r in cases),
                  bf16_correct_retained=sum(r["bf16_exact"] and r["quant_exact"] for r in cases),
                  case0_exact_bf16=cases[0]["bf16_exact"], case0_exact_quant=cases[0]["quant_exact"],
                  ocr_cases=cases)
    if (not result["case0_exact_quant"] or result["quant_exact"] < 9
            or result["quant_exact"] < bf16_exact - 1
            or result["bf16_correct_retained"] < bf16_exact - 1):
        raise ValueError("quantized OCR fidelity gate failed")
    return result
