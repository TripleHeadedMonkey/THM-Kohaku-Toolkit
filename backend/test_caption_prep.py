"""Run in the pinned trainer environment: python -B backend/test_caption_prep.py."""
import json

from caption_prep import load_parser, preview

TEXT = (
    'Mode: Photography\n'
    'Era: Contemporary\n'
    'Theme: A quiet desk still life\n'
    'Additional Tags: blue ceramic mug, warm desk lamp, soft shadows\n'
    'Lighting: A warm desk lamp lights the handle. Reflections catch the rim.\n'
    'Prompt: A blue ceramic mug sits under a warm desk lamp.\n\n'
    'A notebook and pencil rest just beyond the pool of light.'
)


def main():
    parser = load_parser()
    payloads = [TEXT, json.dumps({'mode': 'Photography', 'prompt': 'A café mug.',
                                 'additional_tags': ['blue glaze', 'warm light']})]
    for text in payloads:
        original = text
        wanted = parser.variants(text, profile='subject_first_v1')
        assert preview({'caption': text}) == {k: wanted[k] for k in ('condensed', 'tags')}
        assert text == original
    hybrid = preview({'caption': 'Mode: Photography\nPrompt: A woman kneels beside a bench.\n\nShe wears a green jacket.'})
    assert hybrid['tags'].startswith('Photography, 1girl, kneeling')
    assert 'beside a bench' in hybrid['tags'] and 'green jacket' in hybrid['tags']
    prepared = preview({'caption': TEXT})
    assert 'notebook' not in prepared['condensed']
    assert 'Reflections' not in prepared['condensed']
    assert 'blue ceramic mug, warm desk lamp, soft shadows' in prepared['tags']
    for malformed in ('not structured', '{"mode":', 'Mode: Photography'):
        assert 'error' in preview({'caption': malformed})
    for invalid in ({'caption': 'é' * 32769}, {'caption': ''}, {'caption': TEXT, 'path': 'not accepted'},
                    {'caption': '\ud800'}, None, {'caption': ['bad type']}):
        assert 'error' in preview(invalid)
    print('Caption prep fixture tests passed')


if __name__ == '__main__':
    main()
