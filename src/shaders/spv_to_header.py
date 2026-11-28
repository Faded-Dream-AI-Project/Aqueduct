import struct, sys, os
out = ['// GENERATED from src/shaders/*.comp by spv_to_header.py — do not edit.',
       '// SPIR-V binaries embedded as uint32 arrays; build needs no glslang.',
       '#ifndef AQ_VK_SPV_H', '#define AQ_VK_SPV_H', '#include <stdint.h>', '']
for f in sorted(os.listdir('.')):
    if not f.endswith('.spv'): continue
    name = f[:-4]
    data = open(f, 'rb').read()
    words = struct.unpack('<%dI' % (len(data)//4), data)
    out.append('static const uint32_t aq_spv_%s[] = {' % name)
    for i in range(0, len(words), 8):
        out.append('    ' + ','.join('0x%08xu' % w for w in words[i:i+8]) + ',')
    out.append('};')
    out.append('#define AQ_SPV_%s_LEN %d' % (name.upper(), len(words)))
    out.append('')
out += ['#endif // AQ_VK_SPV_H']
open('../aq_vk_spv.h', 'w').write('\n'.join(out))
print('wrote ../aq_vk_spv.h')
