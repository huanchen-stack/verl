# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import json
import sys
import types
from unittest.mock import MagicMock, patch

from verl.utils.tracking import FileLogger, ValidationGenerationsLogger


def test_validation_generations_logger_logs_trackio_traces():
    mock_trackio = MagicMock()
    mock_trackio.context_vars = types.SimpleNamespace(current_run=MagicMock())
    mock_trackio.context_vars.current_run.get.return_value = None
    mock_trackio.Trace.side_effect = lambda messages, metadata=None: {
        "_type": "trackio.trace",
        "messages": messages,
        "metadata": metadata or {},
    }

    with patch.dict(sys.modules, {"trackio": mock_trackio}):
        ValidationGenerationsLogger().log(
            ["trackio"],
            samples=[["question", "answer", 0.5]],
            step=7,
        )

    mock_trackio.Trace.assert_called_once()
    trace_kwargs = mock_trackio.Trace.call_args.kwargs
    assert trace_kwargs["messages"] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    assert trace_kwargs["metadata"]["source"] == "validation_generations"
    assert trace_kwargs["metadata"]["score"] == 0.5
    mock_trackio.log.assert_called_once()
    assert mock_trackio.log.call_args.kwargs["step"] == 7


def _file_logger_rows(path):
    return [json.loads(line)["step"] for line in path.read_text().splitlines()]


def test_file_logger_resume_keeps_rows_up_to_the_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "m.jsonl"
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(path))
    first = FileLogger("p", "e", resume_step=0)  # fresh run
    for step in range(1, 8):
        first.log({"x": step}, step)
    first.finish()
    with path.open("a") as stream:
        stream.write('{"step": 8, "da')  # killed while writing

    resumed = FileLogger("p", "e", resume_step=5)
    for step in range(6, 9):
        resumed.log({"x": -step}, step)
    resumed.finish()
    assert _file_logger_rows(path) == list(range(1, 9))
    assert json.loads(path.read_text().splitlines()[5])["data"]["x"] == -6
    assert len((tmp_path / "m.jsonl.discarded").read_text().splitlines()) == 3

    FileLogger("p", "e", resume_step=5).finish()  # preempted again before the next checkpoint
    assert _file_logger_rows(path) == [1, 2, 3, 4, 5]
    assert len((tmp_path / "m.jsonl.discarded").read_text().splitlines()) == 6


def test_file_logger_overwrites_without_resume_step(tmp_path, monkeypatch):
    path = tmp_path / "m.jsonl"
    path.write_text('{"step": 1, "data": {}}\n')
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(path))
    FileLogger("p", "e").finish()
    assert path.read_text() == ""
