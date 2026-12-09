from pathlib import Path
import sys


path = Path(sys.argv[1])
original = path.read_bytes()
source = original.decode().replace('\r\n', '\n')


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f'Expected one upstream match for {old!r}')
    source = source.replace(old, new, 1)


replace('    def forward(self, x):\n        N, C, T, V = x.size()',
        '    def forward(self, x, return_topology=False):\n        N, C, T, V = x.size()')
replace('        A = self.PA.cuda(x.get_device())', '        A = self.PA')
replace('        return y, self.hyper_joint\n',
        '        if return_topology:\n            return y, self.hyper_joint, H, W\n        return y, self.hyper_joint\n')
replace('    def forward(self, x):\n        y, h_x = self.gcn1(x)\n        y = self.relu(self.tcn1(y) + self.residual(x))\n        return y, h_x',
        '    def forward(self, x, return_topology=False):\n'
        '        y, h_x, *topology = self.gcn1(x, return_topology=return_topology)\n'
        '        y = self.relu(self.tcn1(y) + self.residual(x))\n'
        '        return y, h_x, *topology')
replace('    def forward(self, x):\n        N, C, T, V, M = x.size()',
        '    def encode_l6(self, x, return_topology=False):\n        N, C, T, V, M = x.size()')
replace('        x, h_x6 = self.l6(x + x4)\n\n        x, h_x7 = self.l7(x)',
        '        x, h_x6, *topology = self.l6(x + x4, return_topology=return_topology)\n'
        '        return x, [h_x1, h_x2, h_x3, h_x4, h_x5, h_x6], topology\n\n'
        '    def classify_l6(self, x, batch_size, num_person):\n'
        '        x, h_x7 = self.l7(x)')
replace('        x = x.view(N, M, c_new, -1)', '        x = x.view(batch_size, num_person, c_new, -1)')
replace('        return self.fc(x), [h_x1, h_x2, h_x3, h_x4, h_x5, h_x6, h_x7, h_x8, h_x9]',
        '        return self.fc(x), [h_x7, h_x8, h_x9]\n\n'
        '    def forward(self, x):\n'
        '        features, early_joints, _ = self.encode_l6(x)\n'
        '        scores, late_joints = self.classify_l6(features, x.size(0), x.size(-1))\n'
        '        return scores, early_joints + late_joints')

if b'\r\n' in original:
    source = source.replace('\n', '\r\n')
path.write_bytes(source.encode())
