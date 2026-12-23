"""AI Toolkit network config policy and translation."""

import math
from pathlib import Path
from skins.aitk_errors import UnsupportedSettings
from custom_components import is_custom, custom_settings


def network_settings(process, errors):
    if not isinstance(process.get('network'),dict):
        raise UnsupportedSettings('Network configuration must be an object')
    network = dict(process['network'])
    # Preserve upstream precedence of rank/linear and linear_alpha/alpha.
    network['linear'] = (network.get('rank') if network.get('rank') is not None
                         else network.get('linear') if network.get('linear') is not None else 4)
    network['linear_alpha'] = network.get('linear_alpha',network.get('alpha',1.))
    if network.get('transformer_only',True) is not True:
        errors.append('Non-transformer-only network imports require a separate supported text-adapter configuration')
    if network.get('old_lokr_format',False) is not False:
        errors.append('Old LoKr serialization is not mapped')
    neuron_dropout=network.get('dropout')
    if neuron_dropout is None:
        neuron_dropout=0.
    if type(neuron_dropout) not in (float,int) or not 0.<=neuron_dropout<1.:
        errors.append('Adapter neuron dropout must be between zero and one (exclusive)')
        neuron_dropout=0.
    for key in sorted(set(network) - {'type', 'linear', 'linear_alpha', 'conv', 'conv_alpha', 'lokr_full_rank', 'lokr_factor', 'network_kwargs', 'pretrained_lora_path', 'rank', 'alpha',
                                       'dropout','transformer_only','old_lokr_format','adapter_component_params','full_weight_component','full_weight_component_params','full_weight_targets','full_weight_max_elements','whole_hadamard_int8'}):
        errors.append('Unmapped network setting: ' + key)
    algo = network.get('type')
    if not is_custom(algo) and algo not in ('lora', 'loha', 'lokr', 'full'):
        errors.append('Adapter type is not supported by this draft')
    if not is_custom(algo) and network.get('adapter_component_params'):
        errors.append('Local adapter settings require a selected custom adapter')
    if algo!='full' and any(network.get(k) for k in ('full_weight_component','full_weight_component_params','full_weight_targets')):
        errors.append('Full-weight components require Full Model target type')
    init_lora = network.get('pretrained_lora_path')
    if init_lora not in (None, ''):
        if (not isinstance(init_lora, str) or Path(init_lora).suffix.lower()!='.safetensors'
                or not Path(init_lora).is_file()):
            errors.append('Pretrained LoRA must be an existing safetensors file')
            init_lora = ''
    conv_rank=network.get('conv')
    conv_alpha=network.get('conv_alpha')
    conv_rank=0 if conv_rank is None else conv_rank
    conv_alpha=0 if conv_alpha is None else conv_alpha
    if type(conv_rank) is not int or conv_rank < 0 or type(conv_alpha) not in (int, float) or not math.isfinite(conv_alpha) or conv_alpha < 0:
        errors.append('Convolution rank and alpha must be nonnegative numbers')
    # Kohaku's MOSS transformer has no convolution modules for this setting to target.
    network_kwargs = network.get('network_kwargs') or {}
    if not isinstance(network_kwargs,dict) or set(network_kwargs) - {'ignore_if_contains','only_if_contains'}:
        errors.append('Nonempty network-specific settings are not mapped')
        network_kwargs={}
    excluded=network_kwargs.get('ignore_if_contains',[])
    included=network_kwargs.get('only_if_contains')
    def valid_filter(values):
        return isinstance(values,list) and len(values)<=64 and all(
            isinstance(v,str) and 0<len(v.strip())<=128 for v in values)
    if not valid_filter(excluded):
        errors.append('Adapter exclusions must be a list of literal module substrings')
        excluded=[]
    if included is not None and (not valid_filter(included) or not included):
        errors.append('Adapter inclusion filters must be a nonempty list of literal module substrings')
        included=None
    excluded=[v.strip() for v in excluded]
    included=[v.strip() for v in included] if included else None
    return (network, neuron_dropout, algo, init_lora, excluded, included)


def lokr_settings(
    algo, network, errors, draft,
):
    if is_custom(algo):
        try:
            draft['ALGO_KWARGS']=custom_settings('adapter',algo,network.get('adapter_component_params') or {})
        except UnsupportedSettings as exc:
            errors.append(str(exc))
    if algo == 'lokr':
        factor = network.get('lokr_factor', -1)
        full = network.get('lokr_full_rank', False)
        if type(factor) is not int or (factor != -1 and factor < 1) or type(full) is not bool:
            errors.append('LoKr factor must be -1 or a positive integer and full-rank must be a boolean')
        else:
            draft['ALGO_KWARGS'] = {'factor': factor, 'full_matrix': full}
            if full:
                # A full Kronecker matrix uses unit scale in AI Toolkit and LyCORIS.
                draft['ALPHA'] = draft['DIM']
