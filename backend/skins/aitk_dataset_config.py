"""AI Toolkit dataset config policy and translation."""

import math
from pathlib import Path
import re
from ai_element_boost_cache import validate_cache
from custom_data_components import apply_dataset_components


def dataset_settings(process, errors, official_edit, trigger):
    raw_train=process.get('train', {})
    datasets = process['datasets']
    if not datasets:
        errors.append('At least one dataset is required')
    areas, translated, dropouts, latent_caches, horizontal_flips = set(), [], set(), set(), set()
    dataset_resolutions, dataset_dropout_rates, dataset_flip_flags, dataset_latent_cache_flags = [], [], [], []
    edit_mode = process.get('kohaku_options', {}).get('EDIT_TRAINING', False)
    if type(edit_mode) is not bool:
        errors.append('EDIT_TRAINING must be a boolean')
        edit_mode = False
    flip_options = process.get('kohaku_options', {})
    if official_edit is not None:
        edit_mode=True
    dataset_mask_requested = any(d.get('mask_path') or d.get('kohaku_qwen_mask_cache') or d.get('alpha_mask') is True for d in datasets)
    native_edit_masks = official_edit is not None and flip_options.get('MASKED_TRAINING') is True and not dataset_mask_requested
    virtual_flips = (not edit_mode and not flip_options.get('ELEMENT_BOOST') and
                     (not flip_options.get('MASKED_TRAINING') or dataset_mask_requested))
    used_virtual_flips = False
    official_target_flips = False
    dataset_network_scales = []
    dataset_trigger_values = []
    regularization_rows = []
    prior_regularization_flags = []
    reg_weight = (process.get('train') or {}).get('reg_weight', 1.)
    if type(reg_weight) not in (int, float) or not math.isfinite(reg_weight) or reg_weight < 0.:
        errors.append('Regularization weight must be a finite nonnegative number')
        reg_weight = 1.
    external_mask_policies = []
    priority_requested = bool(flip_options.get('CAPTION_PRIORITY_SCHEDULE'))
    live_tag_ops = False
    dataset_image_policies=[]
    dataset_batch_sizes=[]
    for d in datasets:
        for key in sorted(set(d) - {'folder_path', 'dataset_path','caption_type','batch_size','type','cache_text_embeddings',
                                   'dataset_component','dataset_component_params','caption_component','caption_component_params',
                                   'mask_component','mask_component_params',
                                   'resolution', 'caption_ext', 'flip_x', 'flip_y', 'flip_captions', 'caption_upside_down', 'buckets','bucket_tolerance','random_crop','random_scale','scale',
                                   'is_reg', 'prior_reg', 'mask_path', 'kohaku_qwen_mask_cache', 'kohaku_qwen_mask_floor', 'kohaku_subject_boost', 'kohaku_subject_boost_strength', 'controls', 'default_caption', 'trigger_word',
                                   'control_path','control_path_1','control_path_2','control_path_3',
                                   'control_from_same_folder','num_controls_from_same_folder','control_transparent_color',
                                   'full_size_control_images',
                                   'caption_dropout_rate', 'cache_latents_to_disk', 'num_repeats',
                                   'shuffle_tokens', 'token_dropout_rate', 'keep_tokens', 'random_triggers', 'random_triggers_max',
                                   'network_weight', 'loss_multiplier', 'kohaku_pair', 'mask_min_value', 'invert_mask', 'alpha_mask',
                                   'num_frames', 'shrink_video_to_frames', 'use_short_captions', 'kohaku_aitk_mask_blur'}):
            errors.append('Unmapped dataset setting: ' + key)
        if d.get('type','image') not in ('image','sd'):
            errors.append('Only MOSS image datasets are supported')
        batch_override=d.get('batch_size')
        if batch_override is not None and (type(batch_override) is not int or batch_override<1):
            errors.append('Per-dataset batch size must be a positive integer')
            batch_override=None
        dataset_batch_sizes.append(batch_override)
        resolutions = d.get('resolution',512)
        if type(resolutions) is int:
            resolutions=[resolutions]
        if (not isinstance(resolutions, list) or not resolutions or any(type(v) is not int or v <= 0 or v % 16 for v in resolutions)):
            errors.append('Dataset resolutions must be positive multiples of 16')
            dataset_resolutions.append([1024])
        else:
            dataset_resolutions.append(resolutions)
            areas.update(v * v for v in resolutions)
        image_fields={'buckets','bucket_tolerance','random_crop','random_scale','scale'}
        qs={k:d.get(k,v) for k,v in {'buckets':True,'bucket_tolerance':64,
                    'random_crop':False,'random_scale':False,'scale':1.}.items()}
        policy_image=None
        if any(k in d for k in image_fields):
            tolerance=qs['bucket_tolerance']
            if (any(type(qs[key]) is not bool for key in ('buckets','random_crop','random_scale'))
                    or type(tolerance) is not int or tolerance<16 or tolerance%16
                    or type(qs['scale']) not in (float,int) or not math.isfinite(qs['scale'])
                    or not .01 <= qs['scale'] <= 8):
                errors.append('Dataset crop settings require boolean flags, a bucket step divisible by 16, and scale 0.01..8')
            elif qs['buckets'] and (qs['random_scale'] or qs['scale']!=1. or tolerance>min(dataset_resolutions[-1])):
                errors.append('Bucketed training currently requires scale one and a bucket step no larger than its resolution')
            elif (qs['random_crop'] or qs['random_scale']) and d.get('cache_latents_to_disk'):
                errors.append('Live random crops cannot use a persistent latent cache in this profile')
            else:
                policy_image=qs
        dataset_image_policies.append(policy_image)
        folder_path=d.get('folder_path')
        dataset_path=d.get('dataset_path')
        path=dataset_path or folder_path or ''
        if not isinstance(path,str) or not path.strip():
            errors.append('A dataset folder or manifest path is required')
            path=''
        if folder_path and dataset_path and folder_path!=dataset_path:
            errors.append('Dataset folder_path and dataset_path disagree')
        manifest=Path(path).suffix.lower()=='.json'
        extension = d.get('caption_type') or d.get('caption_ext', 'txt')
        if not isinstance(extension, str) or not re.fullmatch(r'\.?[A-Za-z0-9_-]+', extension):
            errors.append('Caption extension must be a simple file extension')
            extension = 'txt'
        extension = '.' + extension.lstrip('.')
        short = d.get('use_short_captions', False)
        if type(short) is not bool:
            errors.append('Use short captions must be a boolean')
            short = False
        if short and extension.lower() != '.json' and not manifest:
            errors.append('Short captions currently require JSON sidecars')
        flip_x = d.get('flip_x', False)
        flip_y = d.get('flip_y', False)
        flip_captions=d.get('flip_captions',False)
        upside_down=d.get('caption_upside_down',False)
        if type(flip_x) is not bool or type(flip_y) is not bool:
            errors.append('Horizontal and vertical flips must be booleans')
            flip_x, flip_y = False, False
        if type(flip_captions) is not bool:
            errors.append('Rewrite directions on flip must be a boolean')
            flip_captions=False
        if flip_captions and (official_edit is None or not (flip_x or flip_y)):
            errors.append('Rewrite directions on flip requires an official MOSS Edit target flip')
        if type(upside_down) is not bool:
            errors.append('Label vertical flips as upside down must be a boolean')
            upside_down=False
        if upside_down and (official_edit is None or not flip_y):
            errors.append('Label vertical flips as upside down requires Flip Y in an official MOSS Edit profile')
        if flip_y and not virtual_flips and official_edit is None:
            errors.append('Vertical flips require ordinary image folders without native region masks or Element Boost')
        use_virtual_flip = virtual_flips and (flip_x or flip_y)
        used_virtual_flips |= use_virtual_flip
        native_flip = flip_x and not use_virtual_flip and official_edit is None
        horizontal_flips.add(native_flip)
        dataset_flip_flags.append(native_flip)
        is_reg = d.get('is_reg', False)
        prior_reg = d.get('prior_reg', False)
        if type(is_reg) is not bool or type(prior_reg) is not bool:
            errors.append('Regularization flags must be booleans')
            is_reg, prior_reg = False, False
        if d.get('controls'):
            errors.append('Control inputs are not mapped')
        regularization_rows.append(is_reg)
        prior_regularization_flags.append(prior_reg)
        mask_root = d.get('mask_path')
        policy = None
        random_mask_blur = d.get('kohaku_aitk_mask_blur', False)
        if type(random_mask_blur) is not bool:
            errors.append('Random mask blur must be a boolean')
        if random_mask_blur is True and not (mask_root or d.get('alpha_mask') is True):
            errors.append('Random mask blur requires image alpha or an external mask directory')
        invert_mask = d.get('invert_mask', False)
        alpha_mask = d.get('alpha_mask', False)
        if type(invert_mask) is not bool or type(alpha_mask) is not bool:
            errors.append('Invert mask and image alpha mask must be booleans')
        if alpha_mask is True and mask_root not in (None, ''):
            errors.append('Choose the image alpha or an external mask directory, not both')
        elif alpha_mask is True or mask_root not in (None, ''):
            floor = d.get('mask_min_value', 0.1)
            if not alpha_mask and (not isinstance(mask_root, str) or not mask_root.strip()):
                errors.append('External mask directory must be a nonempty path')
            elif type(floor) not in (int, float) or not math.isfinite(floor) or not 0 <= floor <= 1:
                errors.append('Mask minimum must be between zero and one')
            else:
                policy = {'folder':mask_root, 'floor':float(floor), 'invert':bool(invert_mask),
                          'alpha':alpha_mask is True}
                if random_mask_blur is True:
                    policy['random_blur'] = True
        elif invert_mask is True:
            errors.append('Invert mask requires image alpha or an external mask directory')
        ai_cache = d.get('kohaku_qwen_mask_cache')
        if ai_cache not in (None, ''):
            boost_floor = d.get('kohaku_qwen_mask_floor', .75)
            if edit_mode or manifest:
                errors.append('AI Element Boost currently requires a regular MOSS Base image folder')
            elif mask_root or alpha_mask or invert_mask or random_mask_blur or flip_options.get('ELEMENT_BOOST'):
                errors.append('AI Element Boost cannot be combined with another mask source or legacy Element Boost')
            elif type(ai_cache) is not str or not ai_cache.strip():
                errors.append('AI Element Boost needs a prepared cache directory')
            elif type(boost_floor) not in (int, float) or not math.isfinite(boost_floor) or not 0 < boost_floor <= 1:
                errors.append('AI Element Boost base weight must be greater than zero and at most one')
            else:
                try:
                    receipt = validate_cache(ai_cache, path, extension or 'txt')
                    policy = {'folder':ai_cache, 'floor':float(boost_floor), 'invert':False,
                              'alpha':False, 'ai_element_boost_cache_sha256':receipt}
                except (ValueError, OSError) as exc:
                    errors.append(str(exc))
        if native_edit_masks:
            policy = {'native_sidecar':True, 'floor':float(flip_options.get('MASK_FLOOR',.1))}
        external_mask_policies.append(policy)
        default_caption = d.get('default_caption')
        if default_caption is not None and not isinstance(default_caption, str):
            errors.append('Default caption must be text')
            default_caption = None
        dataset_trigger = d.get('trigger_word')
        if dataset_trigger is not None and not isinstance(dataset_trigger, str):
            errors.append('Dataset trigger word must be text or null')
            dataset_trigger = None
        dataset_trigger = trigger if dataset_trigger is None else dataset_trigger
        dataset_trigger_values.append(dataset_trigger)
        if dataset_trigger != trigger:
            if flip_options.get('DOP_ENABLED'):
                errors.append('Dataset-specific triggers are not yet supported with native DOP options')
        cache_latents = d.get('cache_latents_to_disk', False)
        if type(cache_latents) is not bool:
            errors.append('Disk latent caching must be a boolean')
            dataset_latent_cache_flags.append(False)
        else:
            latent_caches.add(cache_latents)
            dataset_latent_cache_flags.append(cache_latents)
        dropout = d.get('caption_dropout_rate', 0)
        if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout <= 1:
            errors.append('Caption dropout must be a finite number between 0 and 1')
            dataset_dropout_rates.append(0.0)
        else:
            dropouts.add(float(dropout))
            dataset_dropout_rates.append(float(dropout))
        if d.get('num_frames', 1) != 1:
            errors.append('Video datasets are not supported')
        repeats = d.get('num_repeats', 1)
        if type(repeats) is not int or repeats < 1:
            errors.append('Dataset repeats must be a positive integer')
            repeats = 1
        network_scale = d.get('network_weight', 1)
        if type(network_scale) not in (int, float) or not math.isfinite(network_scale):
            errors.append('Dataset network weight must be finite')
            network_scale = 1
        dataset_network_scales.append(float(network_scale))
        loss_multiplier = d.get('loss_multiplier', 1)
        if type(loss_multiplier) not in (int, float) or not math.isfinite(loss_multiplier) or loss_multiplier < 0:
            errors.append('Dataset loss multiplier must be a finite nonnegative number')
            loss_multiplier = 1
        if is_reg:
            loss_multiplier *= reg_weight
        pair = d.get('kohaku_pair')
        has_controls=any(d.get(k) for k in ('control_path','control_path_1','control_path_2','control_path_3'))
        same_folder=d.get('control_from_same_folder',False)
        count=d.get('num_controls_from_same_folder',1)
        color=d.get('control_transparent_color',[0,0,0])
        full_ref=d.get('full_size_control_images',True)
        if type(same_folder) is not bool or type(count) is not int or not 1<=count<=4:
            errors.append('Same-folder MOSS control count must be an integer from one to four')
            same_folder,count=False,1
        if (not isinstance(color,(list,tuple)) or len(color)!=3 or
                any(type(c) is not int or not 0<=c<=255 for c in color) or type(full_ref) is not bool):
            errors.append('MOSS reference preprocessing needs three RGB bytes and a boolean full-size setting')
            color,full_ref=[0,0,0],True
        if (has_controls or same_folder or list(color)!=[0,0,0] or not full_ref) and official_edit is None:
            errors.append('Control folders require an official MOSS edit preset')
        if manifest and (edit_mode or use_virtual_flip or priority_requested or policy
                or flip_options.get('MASKED_TRAINING') or flip_options.get('ELEMENT_BOOST')):
            errors.append('JSON manifests currently support ordinary MOSS without flips, external masks or caption priorities')
        if official_edit is not None:
            from kohakumoss.training.edit_mode.aitk_controls import ordered_control_folders
            try:
                controls=[str(p) for p in ordered_control_folders(d)]
                if (not controls and not same_folder) or (controls and same_folder) or pair:
                    raise ValueError('Official MOSS editing needs ordered control folders or same-folder controls, not both or native pairs')
            except ValueError as exc:
                errors.append(str(exc))
                controls=[]
            if flip_x or flip_y:
                official_target_flips=True
            if list(color)!=[0,0,0] or not full_ref:
                official_edit.setdefault('source_reference_preprocessing',{})[str(len(translated))]=[list(color),full_ref]
            translated.append({'source':'aitk_moss_control_folder','path':path,
                **({'same_folder_count':count} if same_folder else {}),
                'control_paths':controls,**({'native_sidecars':True} if native_edit_masks else {}),'txt_as':'nl','extension':extension,'use_short':short,
                **({'flip_x':flip_x,'flip_y':flip_y} if flip_x or flip_y else {}),
                **({'flip_captions':True} if flip_captions else {}),
                **({'caption_upside_down':True} if upside_down else {}),
                'weight':float(repeats),'loss_weight':float(loss_multiplier)})
        elif edit_mode:
            if path.lower().endswith('.jsonl') and (extension.lower() != '.txt' or short):
                errors.append('JSONL edit manifests use their instruction field and do not use caption sidecar options')
            if pair is None:
                pair = {}
            if not isinstance(pair, dict) or set(pair) - {'source_dir', 'target_dir', 'caption_dir'}:
                errors.append('Paired dataset configuration contains unsupported fields')
                pair = {}
            if any(value is not None and (not isinstance(value, str) or not value.strip()) for value in pair.values()):
                errors.append('Paired dataset folder names must be nonempty strings')
            custom_pair = extension.lower() != '.txt' or short or bool(default_caption)
            translated.append({'source': 'edit_pairs', 'path': path,
                               'weight': float(repeats), 'loss_weight': float(loss_multiplier), **pair,
                               **({'extension': extension, 'use_short': short, 'default_caption': default_caption or ''} if custom_pair else {})})
        else:
            if pair:
                errors.append('Paired dataset settings require edit training to be enabled')
            source = ('aitk_image_manifest' if manifest else 'aitk_flip_folder' if use_virtual_flip else
                      'folder' if extension.lower() == '.txt' else 'aitk_caption_folder')
            translated.append({'source': source, 'path': path,
                               **({'txt_as':'nl'} if not manifest else {}),
                               'weight': float(repeats), 'loss_weight': float(loss_multiplier),
                               **({'extension': extension, 'use_short': short} if source != 'folder' else {}),
                               **({'flip_x': flip_x, 'flip_y': flip_y} if use_virtual_flip else {})})
        shuffle = d.get('shuffle_tokens', False)
        tag_rate = d.get('token_dropout_rate', 0.)
        tag_keep = d.get('keep_tokens', 0)
        random_triggers=d.get('random_triggers') or []
        if isinstance(random_triggers,str):
            try:
                random_triggers=Path(random_triggers).read_text(encoding='utf-8-sig').splitlines()
            except OSError as exc:
                errors.append(f'Random trigger list file cannot be read: {exc}')
                random_triggers=[]
        if not isinstance(random_triggers,list) or any(not isinstance(v,str) for v in random_triggers):
            errors.append('Random triggers must be a list of text values or a text-file path')
            random_triggers=[]
        random_triggers=[v.strip() for v in random_triggers if v.strip()]
        random_max=d.get('random_triggers_max',1)
        if type(random_max) is not int or random_max<1 or (random_triggers and random_max>len(random_triggers)):
            errors.append('Maximum random triggers must be positive and no greater than the list size')
            random_max=1
        if (type(shuffle) is not bool or type(tag_rate) not in (int, float) or
                not math.isfinite(tag_rate) or not 0 <= tag_rate <= 1 or
                type(tag_keep) is not int or tag_keep < 0):
            errors.append('Tag operations require a boolean shuffle, rate in [0,1] and nonnegative keep count')
            shuffle, tag_rate, tag_keep = False, 0., 0
        if shuffle or tag_rate or random_triggers:
            if priority_requested:
                errors.append('Tag operations require captions without caption priorities')
            live_tag_ops = True
            translated[-1]['caption'] = {'template':'aitk_tag_caption', 'default':default_caption or '',
                'trigger':dataset_trigger,'prepend_trigger':not is_reg,
                'dropout':float(tag_rate),'keep':tag_keep,'shuffle':shuffle,
                'random_triggers':random_triggers,'random_triggers_max':random_max}
        elif priority_requested and default_caption:
            if edit_mode:
                errors.append('Default caption for caption-priority scheduling requires an ordinary image folder')
            else:
                try:
                    from kohakumoss.training.caption_priority import variants
                    variants(default_caption)
                except ValueError as exc:
                    errors.append(f'Default caption for caption-priority scheduling must be structured: {exc}')
                else:
                    translated[-1].update(source='aitk_priority_fallback_folder',
                                          fallback_caption=default_caption,
                                          extension=extension, use_short=short)
        elif not priority_requested and (default_caption or dataset_trigger):
            translated[-1]['caption'] = {'template': 'aitk_default_caption', 'default': default_caption or '', 'trigger': dataset_trigger}
            if is_reg:
                translated[-1]['caption']['prepend_trigger'] = False
        apply_dataset_components(d, translated[-1], errors, priority_requested=priority_requested, edit_mode=edit_mode)
    if (len(dropouts) > 1 or len(latent_caches) > 1) and flip_options.get('KANDINSKY_UPSCALE'):
        if flip_options.get('NUM_WORKERS') != 0:
            errors.append('Per-dataset dropout or latent caching with Kandinsky requires NUM_WORKERS=0')
    return (
        raw_train, datasets, areas, translated, dropouts, latent_caches, horizontal_flips,
        dataset_resolutions, dataset_dropout_rates, dataset_flip_flags, dataset_latent_cache_flags,
        edit_mode, flip_options, native_edit_masks, used_virtual_flips, official_target_flips,
        dataset_network_scales, dataset_trigger_values, regularization_rows,
        prior_regularization_flags, external_mask_policies, live_tag_ops, dataset_image_policies,
        dataset_batch_sizes,
    )


def dataset_planner_settings(
    raw_train, errors, dataset_batch_sizes, dataset_image_policies, dataset_resolutions,
    datasets, draft, edit_mode, areas, horizontal_flips,
    dataset_flip_flags, process,
):
    pool=raw_train.get('pool_datasets')
    if pool is not None and type(pool) is not bool:
        errors.append('Pool datasets must be a boolean')
        pool=None
    has_source_batch=any(n is not None and n!=draft.get('BATCH_SIZE') for n in dataset_batch_sizes)
    if has_source_batch and pool is None:
        pool=False
    if pool is not None:
        dataset_image_policies=[policy or {'buckets':True,'bucket_tolerance':min(64,min(sizes)),
                                 'random_crop':False,'random_scale':False,'scale':1.}
                                for policy,sizes in zip(dataset_image_policies,dataset_resolutions,strict=True)]
    policies=any(dataset_image_policies)
    bucket_modes={bool((policy or {}).get('buckets',True)) for policy in dataset_image_policies}
    if len(bucket_modes)>1:
        errors.append('AI Toolkit needs the same bucketing mode on every dataset')
    if policies and bucket_modes=={False} and any(d.get('batch_size') is not None for d in datasets):
        errors.append('Per-dataset batch size is only valid with buckets')
    if has_source_batch:
        default_batch=draft.get('BATCH_SIZE',1)
        dataset_batch_sizes=[n if n is not None else default_batch for n in dataset_batch_sizes]
        draft['BATCH_SIZE']=max([default_batch,*dataset_batch_sizes])
    if (policies or pool is not None) and edit_mode:
        errors.append('Explicit crop or pooled batching is not yet verified with edit datasets')
    if len(areas) == 1 and len(horizontal_flips) <= 1 and not policies and pool is None:
        draft['TARGET_AREA'] = next(iter(areas))
    elif areas:
        draft['TARGET_AREA'] = max(areas)
        draft['RESOLUTION_MODE'] = 'aitk_dataset_resolutions'
        draft['PLANNER_KWARGS'] = {'dataset_resolutions': dataset_resolutions}
        if policies:
            draft['PLANNER_KWARGS']['image_policies']=dataset_image_policies
            if bucket_modes=={False}:
                draft['PLANNER_KWARGS']['drop_last']=False
        if pool is not None:
            draft['PLANNER_KWARGS']['pool']=pool
        if has_source_batch:
            draft['PLANNER_KWARGS']['dataset_batch_sizes']=dataset_batch_sizes
        if len(horizontal_flips) > 1:
            draft['PLANNER_KWARGS']['dataset_flips'] = dataset_flip_flags
        if process.get('kohaku_options', {}).get('RESOLUTION_SCHEDULE'):
            errors.append('Per-dataset resolution or flip choices cannot yet be combined with resolution scheduling')
        if process.get('kohaku_options', {}).get('KANDINSKY_UPSCALE'):
            errors.append('Per-dataset resolution or flip choices cannot yet be combined with Kandinsky upscaling')
        options = process.get('kohaku_options', {})
        if len(areas) > 1 and options.get('STATIC_NOISE_FILE') and options.get('STATIC_NOISE_FIT', 'strict') == 'strict':
            errors.append('Multiple resolutions with imported noise require center-crop fitting')
