#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Short anomaly reports under ``dfx/report``."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

# Keys that often carry raw token id lists (content / PII risk in shared logs).
_TOKEN_ID_DETAIL_KEYS = frozenset(
    {
        "window_token_ids",
        "sampled_token_ids",
        "accepted_token_ids",
        "prompt_token_ids",
        "output_token_ids",
        "window_sampled_token_ids",
        "window_accepted_token_ids",
    }
)


def redact_report_detail(detail: dict[str, Any] | None, *, enabled: bool = True) -> dict[str, Any]:
    """Replace token-id lists with length placeholders when redaction is on."""
    if not detail:
        return {}
    if not enabled:
        return dict(detail)
    out: dict[str, Any] = {}
    for key, value in detail.items():
        if key in _TOKEN_ID_DETAIL_KEYS or str(key).endswith("_token_ids"):
            if isinstance(value, list):
                out[key] = f"<redacted len={len(value)}>"
            else:
                out[key] = "<redacted>"
        else:
            out[key] = value
    return out


class DfxReportWriter:
    """Write short anomaly records under ``dfx/report``.

    Filenames include millisecond + pid so concurrent ranks do not collide on
    the same second-granularity stamp.
    """

    def __init__(
        self,
        report_dir: str | Path,
        *,
        redact_token_ids: bool = True,
    ) -> None:
        self.report_dir = Path(report_dir)
        self.redact_token_ids = bool(redact_token_ids)
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        anomaly_type: str,
        req_id: str | None = None,
        detail: dict[str, Any] | None = None,
        rank_tag: str | None = None,
    ) -> Path | None:
        """Write one anomaly line. Returns report file path or None on failure."""
        try:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            report_path = self.report_dir / f"anomaly_{stamp}_pid{os.getpid()}.log"
            safe_detail = redact_report_detail(detail, enabled=self.redact_token_ids)
            record = {
                "ts": datetime.now().isoformat(timespec="milliseconds"),
                "unix_ts": round(time.time(), 3),
                "anomaly_type": anomaly_type,
                "req_id": req_id,
                "rank": rank_tag,
                "detail": safe_detail,
                "redacted": self.redact_token_ids,
            }
            line = json.dumps(record, ensure_ascii=False)
            with report_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            logger.info(
                "[DFX report] anomaly_type=%s req_id=%s path=%s redacted=%s",
                anomaly_type,
                req_id,
                report_path,
                self.redact_token_ids,
            )
            return report_path
        except Exception as exc:
            logger.error("[DFX report] write failed dir=%s error=%s", self.report_dir, exc)
            return None
