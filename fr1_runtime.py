from fr1_runtime_base import DECODE_MODE, DECODE_FNS, DecodeModeMismatch, assert_checkpoint_decode
READ_KEYS = ('uai_reason.fr1.decode_mode',)

def read_decode_mode(gguf_path):
    import gguf
    r = gguf.GGUFReader(gguf_path)
    for key in READ_KEYS:
        f = r.get_field(key)
        if f is not None:
            return (str(f.contents()), key)
    return (None, None)

def assert_decode_mode(gguf_path, expected=DECODE_MODE):
    got, key = read_decode_mode(gguf_path)
    if got is None:
        raise DecodeModeMismatch('GGUF  decode_mode')
    if got != expected:
        raise DecodeModeMismatch('decode_mode=' + str(got) + '' + str(expected) + '')
    return dict(path=gguf_path, key=key, decode_mode=got, decode_function=DECODE_FNS.get(got), assertion='passed', expected=expected)

def decode_guard_report(gguf_path, ckpt_path=None):
    out = dict(gguf=assert_decode_mode(gguf_path))
    if ckpt_path:
        out['checkpoint'] = assert_checkpoint_decode(ckpt_path)
    out['mutual_exclusion'] = 'loader  uai_reason.fr1.decode_mode'
    return out
