# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
from rouge import Rouge

scorer = Rouge()


def calculate_metrics(df: pd.DataFrame) -> list[dict]:
    scores = []
    for index, row in df.iterrows():
        try:
            score = scorer.get_scores(hyps=row["predicted_answer"].strip(), refs=row["needle"].strip())[0]
        except ValueError:
            # ROUGE rejects empty text, including answers containing only periods.
            score = {metric: {stat: 0.0 for stat in ("p", "r", "f")} for metric in ("rouge-1", "rouge-2", "rouge-l")}
        scores.append(score)
    return scores
