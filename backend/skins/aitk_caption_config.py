"""AI Toolkit caption config policy and translation."""

def caption_policy(
    draft, dataset_trigger_values, errors, trigger, preserve_trigger,
    dataset_dropout_rates, live_tag_ops, aitk_dop, regularization_rows,
):
    priority_dataset_triggers = None
    if draft.get('CAPTION_PRIORITY_SCHEDULE'):
        if any(t != trigger for t in dataset_trigger_values):
            priority_dataset_triggers = dataset_trigger_values
            from kohakumoss.training.caption_priority import PrioritySchedule
            try:
                schedule = PrioritySchedule(draft['CAPTION_PRIORITY_SCHEDULE'])
                if any(weights['trigger'] > 0 for _,weights in schedule.phases):
                    explicit = draft.get('CAPTION_PRIORITY_TRIGGER', '')
                    if not explicit and not all(dataset_trigger_values):
                        errors.append('Trigger-only caption priority needs a trigger for every dataset')
                    elif not explicit:
                        draft['CAPTION_PRIORITY_TRIGGER'] = dataset_trigger_values[0]
            except (ValueError, TypeError, AttributeError) as exc:
                errors.append(f'Invalid caption priority schedule: {exc}')
        if trigger and not draft.get('CAPTION_PRIORITY_TRIGGER'):
            draft['CAPTION_PRIORITY_TRIGGER'] = trigger
    if draft.get('PLATO_KEY') and draft.get('TEXT_CACHE') != 'off':
        errors.append('The 2B Plato encoder does not yet support text embedding caching')
    preserve_active = bool(preserve_trigger and any(t and rate>0 for t,rate in zip(dataset_trigger_values,dataset_dropout_rates,strict=True)))
    per_dataset_preservation = dataset_trigger_values if preserve_active and any(t!=trigger for t in dataset_trigger_values) else None
    workers = draft.get('NUM_WORKERS')
    worker_caption_policy = False
    worker_priority_policy = None
    wants_worker_priority = bool(draft.get('CAPTION_PRIORITY_SCHEDULE') and (trigger or priority_dataset_triggers))
    if workers is None and (live_tag_ops or per_dataset_preservation is not None or wants_worker_priority):
        # AI Toolkit imports do not carry Kohaku's worker-selection field.
        draft['NUM_WORKERS'] = workers = 0
    if workers != 0 and (live_tag_ops or per_dataset_preservation is not None or wants_worker_priority or
                         (preserve_active and aitk_dop and type(workers) is int and workers > 0)):
        if type(workers) is not int or workers < 1:
            errors.append('Select an explicit loader worker count for tag operations, priority triggers or dataset-specific dropout preservation')
        elif (any(regularization_rows) or
              any(draft.get(key) for key in ('RESOLUTION_SCHEDULE', 'KANDINSKY_UPSCALE', 'TRAIN_QWEN_TEXT'))):
            errors.append('Multi-worker caption processing does not support resolution schedules, Kandinsky, regularization or text encoder training')
        else:
            worker_caption_policy = True
            if wants_worker_priority:
                worker_priority_policy = {'trigger':trigger, 'dataset_triggers':priority_dataset_triggers,
                                          'preserve':preserve_active}
    return (
        priority_dataset_triggers, preserve_active, per_dataset_preservation, workers, worker_caption_policy,
        worker_priority_policy,
    )
