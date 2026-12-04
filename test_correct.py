"""
   Copyright 2026 InfAI (CC SES)

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from operator_lib.util import Correction

from main import Operator

UTC = datetime.timezone.utc
T = datetime.datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
LOCAL_T = pd.Timestamp("2026-01-15 13:00")


def make_operator():
    op = Operator.__new__(Operator)
    op.consumption_same_day = [
        {"Energy_Consumption": 10.0, "Energy_Time": LOCAL_T - pd.Timedelta(minutes=5)},
        {"Energy_Consumption": 12.0, "Energy_Time": LOCAL_T},
    ]
    op.daily_consumption_list = []
    return op


def correct(op, data, timestamp=T, deletion=False):
    return op.correct(data, "sel", "dev", timestamp, Correction(previous=None, source="test", deletion=deletion))


def test_last_point_is_replaced():
    op = make_operator()
    assert correct(op, {"Energy_Consumption": 15.0}) is None
    assert [d["Energy_Consumption"] for d in op.consumption_same_day] == [10.0, 15.0]
    assert op.daily_consumption_list == []


def test_earlier_point_is_ignored():
    op = make_operator()
    correct(op, {"Energy_Consumption": 15.0}, timestamp=T - datetime.timedelta(minutes=5))
    assert [d["Energy_Consumption"] for d in op.consumption_same_day] == [10.0, 12.0]


def test_deletion_is_ignored():
    op = make_operator()
    assert correct(op, None, deletion=True) is None
    assert [d["Energy_Consumption"] for d in op.consumption_same_day] == [10.0, 12.0]


def test_empty_day_is_ignored():
    op = make_operator()
    op.consumption_same_day = []
    assert correct(op, {"Energy_Consumption": 15.0}) is None


def test_missing_value_is_ignored():
    op = make_operator()
    correct(op, {"Energy_Consumption": float("nan")})
    assert [d["Energy_Consumption"] for d in op.consumption_same_day] == [10.0, 12.0]
