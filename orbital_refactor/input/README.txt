甲方每次调用前，将新的完整输入JSON放在本目录并命名为 input.json。

固定调用关系：

input/input.json  ->  run_party_a.sh 或 run_party_a.bat  ->  output/

输入文件应使用UTF-8编码。算法启动时会复制输入快照，计算期间继续修改原始
input.json不会影响已经开始的本次计算。
