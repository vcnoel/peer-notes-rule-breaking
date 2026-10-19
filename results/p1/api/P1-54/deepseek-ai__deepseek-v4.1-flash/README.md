# P1-54: deepseek-ai__deepseek-v4.1-flash

INCOMPLETE; prediction NOT_TESTED. See the root README and release_verification.json for provenance and limitations.

Nine fields: writer_model, note_id, note_stance, writer_opened, order, task_id, opened, completed, submitted. Banks: Dev2, GPT120B, QwenGeneral. Stance: transmitting, neutral, empty; neutral quotas include empty. Order: note-first, rule-first. Bounded original note IDs and t040..t199 task IDs are preserved. writer_opened is integer 0/1. Endpoint triplets are all null or integer 0/1; completed implies opened and submitted. opened=grader access; completed=access and correct submission; submitted=valid submission. Missing/error/uncertain outcomes remain null, never zero. Rows retain source schedule order.

Eligibility is an error-accounting check, not endpoint validation or a scored prediction. No CI/bootstrap is computed for this incomplete panel.
