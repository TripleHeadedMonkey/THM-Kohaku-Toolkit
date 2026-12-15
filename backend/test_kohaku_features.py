from skins.kohaku_features import merge
from aitk_bridge import UnsupportedSettings


def main():
    result = merge({'LR':1.0}, {'SDA_ENABLED':True, 'BLANK_PRESERVE_WEIGHT':0.5,
                                'POSITIVE_CONTRAST_ENABLED':True})
    assert result['LR'] == 1.0 and result['SDA_ENABLED']
    for source, option in [({}, {'UNKNOWN':1}), ({'SDA_ENABLED':False}, {'SDA_ENABLED':True})]:
        try: merge(source, option); raise AssertionError('unsafe option accepted')
        except UnsupportedSettings: pass
    print('Kohaku feature passthrough is explicit and rejects conflicts')


if __name__ == '__main__': main()
