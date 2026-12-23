# 견주기

사람이나 프로그램이 IR 파일을 고쳐 빠르게 만들려고 한다. 값은 그대로인가, 시간은 어디로 가는가? 여기 나오는 명령들은 IR 파일을 받으므로 미리 나눌 필요가 없다.

## 값이 같은가

`moonlet compare` 는 기준 파일과 고친 파일을 같은 입력으로 돌려 결과를 맞댄다. 여기서는 `hidden` 대신 `ffn` 을 나눴다.

```console
$ moonlet compare examples/matmul-2-chips.system.moonlet examples/matmul-2-chips-ffn.system.moonlet --random 1
seed 1: same
  largest difference 2.220446049250313e-16 at y[tok 7, ffn 5]: reference -1.8010417515160855, changed -1.8010417515160853; allowed 1.8845053754115683e-10
{"result": "same", "why": null, "value": "y", "largest_difference": 2.220446049250313e-16, "at": {"seed": 1, "cell": {"tok": 7, "ffn": 5}, "reference": -1.8010417515160855, "changed": -1.8010417515160853}, "allowed": 1.8845053754115683e-10, "same_bits": false, "hidden_cells": 0, "first_different": null, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

마지막 줄은 같은 내용의 JSON 이다. 결과가 같을 때만 종료 코드가 0 이다. 기준 결과에서 가장 큰 칸의 10⁻¹⁰ 까지는 달라도 된다. 반올림에는 넉넉한 폭이다 (`--tolerance` 로 다른 비율을 준다). `bf16` 처럼 자릿수가 적은 형식으로 계산하는 곳이 있으면 폭이 더 넓다.

[`two-products-wrong.system.moonlet`](../../examples/two-products-wrong.system.moonlet) 은 타입이 같은 두 값 가운데 틀린 쪽을 곱한다. 타입은 모두 맞아서 `check` 는 어김을 찾지 못한다. `compare` 는 찾아내고, 처음으로 달라진 값도 알려 준다.

```console
$ moonlet check examples/two-products-wrong.system.moonlet | sed '$d'
examples/two-products-wrong.system.moonlet: 9 instructions, 0 violations, 1 notes
  note RT1  nvswitch:ar1 (line 11): u is neither read nor returned (SPEC 6.2)
$ moonlet compare examples/two-products.system.moonlet examples/two-products-wrong.system.moonlet --random 1 | sed '$d'
seed 1: different
  largest difference 3.5984578321582275 at y[tok 7, c 3]: reference 2.371087853219664, changed -1.2273699789385633; allowed 2.371087853219664e-10
first value of the same name that differs: y, made by chip:m3 in the reference and chip:m3 in the changed file
  largest difference 3.5984578321582275 at y[tok 7, c 3]; allowed 2.371087853219664e-10
  compared by name: 8 values besides the result; the same name is taken to mean the same value
```

[다른 프로젝트에 보고된 실수](../../examples/reported-bugs/README.md)를 작은 파일로 옮긴 예도 있다. `check` 가 찾는 것, `compare` 만 찾는 것, 둘 다 못 찾는 것이 있다.

- **seed 는 여럿 주는 것이 좋다**: `--random 1,2,3`. 직접 만든 입력은 `--inputs <폴더>` 로 준다. `lookup` 의 `ids` 가 되는 입력에는 줄 번호를 준다.
- **같아 보여도 증명하는 것이 없으면 성공이 아니다.** 결과가 모두 0 이거나 모두 같은 수일 때, 양쪽에 NaN 이 있을 때, 두 파일의 입력 · 축 · 크기가 달라 돌리지 못했을 때다. 답은 `nothing proven` 이나 `not compared` 이고, 까닭을 함께 적고, 종료 코드는 1 이다.
- **시험이지 증명이 아니다.** 그 입력에 대해서만 말해 준다.

허용 오차와 JSON 의 뜻은 [도구 참고 (영어)](../tools-reference.md#comparing-two-systems) 에 있다.

## 모델이 말하는 것을 계산하는가

모델이 있으면 `moonlet same` 에는 기준 파일도 입력도 필요 없다. 아무것도 돌리지 않으므로 여기서 돌리기에 너무 큰 모델에도 된다. 조각을 옮기기만 하는 것은 빼고, 남은 것을 입력에 대한 식으로 적어, 배치가 가리키는 모델의 식과 맞댄다.

```console
$ moonlet same examples/two-products.place.moonlet examples/two-products.system.moonlet
same
$ moonlet same examples/two-products.place.moonlet examples/two-products-wrong.system.moonlet
different
examples/two-products.logical.moonlet:6:12: chip:m3: matmul v[tok, b], W[b, c] contract=b is not product of the model: it reads v here and u in the model
  | return u *[b] W
  |          ^
```

- **배치와 다르게 나눈 시스템도 된다.** 배치에서는 모델과 그 함수만 가져온다.
- **`different`** 는 모델에 없는 것을 계산하는 첫 줄과 모델의 그 자리를 함께 알려 준다. 결과가 조각으로 있거나 축의 차례가 달라도 다르다고 한다.
- **`unclear`** 는 아무 말도 할 수 없다는 뜻이고, 까닭을 함께 적는다. 종료 코드는 `same` 일 때만 0 이다.
- **보지 못하는 것**: 모델을 잘못 읽은 것, 명령이 말하는 것과 다르게 계산하는 kernel, 반올림. (a + b) + c 와 a + (b + c) 처럼 계산 법칙으로만 같은 식은 `different` 다.

### 여러 명령을 하나로

`op` 줄은 ([SPEC 1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)) 명령이 축을 어떻게 다루는지만 말하고 무엇을 계산하는지는 말하지 않는다. [`two-products-in-one.system.moonlet`](../../examples/two-products-in-one.system.moonlet) 의 `chain` 은 `matmul` 둘의 일을 한다.

```console
$ moonlet same examples/two-products.place.moonlet examples/two-products-in-one.system.moonlet
unclear
examples/two-products-in-one.system.moonlet: chip:c1: nothing says what chain computes. The model does not have it
  help: if its result has the name of a value of the model, --assume chain takes it for that value and compares the rest
$ moonlet same examples/two-products.place.moonlet examples/two-products-in-one.system.moonlet --assume chain
same, if this is what these instructions compute, which was not checked:

chain at chip:c1
  chain(x, V, W):
    return x *[a] V *[b] W
```

`--assume` 은 그 명령의 결과를 모델에서 이름이 같은 값으로 친다. 여기서는 돌려주는 값이다. 나머지는 견주고, 함수는 모델이 피연산자에서 거기까지 계산하는 것이다. **이것을 kernel 과 맞대 보아야 한다.** 다른 어디서도 확인하지 않는다. `--assume` 은 여러 번 줄 수 있다.

모델에서 그 값을 내는 데 필요한 것을 명령이 읽지 않으면 답은 `different` 다. 같은 명령이 두 가지를 계산해야 하면 `unclear` 다. 한 층에서만 `k` 와 `v` 를 바꾼 것이 그런 예다.

## PyTorch 프로그램이 IR 이 말하는 대로 했는가

사람이 `torch.distributed` 로 쓴 프로그램을 따라가 볼 수 있다. [`examples/followed/matmul.py`](../../examples/followed/matmul.py) 는 어느 텐서가 입력인지, 그 조각이 어디서 시작하는지, 어느 것이 결과인지 말한다.

```python
with Log(sys.argv[1]) as log:
    log.input("x", x, start=[0, 2 * rank])
    log.input("W", W, start=[2 * rank, 0])
    y = x @ W
    dist.all_reduce(y)
    if sys.argv[1] == "twice":
        dist.all_reduce(y)
    log.result(y)
```

rank 마다 기록을 하나씩 쓴다. PyTorch 의 어느 backend 에서도 된다. `moonlet follow` 는 그 기록을 IR 파일과 맞대고, PyTorch 가 필요 없다.

```console
$ moonlet follow examples/matmul-2-chips.system.moonlet examples/followed/right
matches, if the inputs have the cells that the run says
$ moonlet follow examples/matmul-2-chips.system.moonlet examples/followed/twice
different
  rank 0 1, matmul.py:27: all_reduce of y, which every rank has whole, so it is counted 2 times
```

이름과 시작 칸을 손으로 적지 않아도 된다. 모듈은 가중치의 이름을, `forward` 는 인자의 이름을 갖고 있다:

```python
with Log("logs", model, names={"layers.{layer}.mlp.up_proj.weight": "layers_mlp_up"}):
    y = model(x)
```

실행이 읽은 것이 입력이고, `forward` 가 돌려준 것이 결과다. `names` 는 IR 이 다르게 부르는 것만 적는다. `{layer}` 는 아무 번호나 된다. 함수라면 `y = log.call(f, x, W)` 가 같은 일을 한다. 짝을 못 찾은 이름은 실행 쪽과 IR 쪽을 모두 보여 준다.

- **`different`** 는 어느 rank 가 Python 파일의 어느 줄에서 다른지 함께 알려 준다. IR 에 없는 일을 했다는 뜻이다. 다른 값 · 조각 · 그룹 · 줄이는 방법, `wait()` 하기 전에 쓴 결과, 서로 기다리는 rank 가 그렇다. 수는 우연히 맞을 수 있다.
- **`looks equal`** 은 `moonlet follow` 가 모르는 연산이 기록에 있지만, 임의의 입력 몇 벌로 계산한 결과의 칸은 같다는 뜻이다. 증명은 아니다. 아주 작은 eps 는 드러나지 않는다.
- **`unclear`** 는 아무 말도 할 수 없다는 뜻이고, 까닭을 함께 적는다. 종료 코드는 `matches` 일 때만 0 이다.
- **`start` 는 빼도 된다.** 그러면 그 조각을 IR 이 그 장치에 준 조각으로 보고, 답에 그것이 조건이라고 적는다. `--inputs` 는 칸을 견준다.
- **보지 못하는 것**: 틀리게 계산하는 kernel. 기록에는 이름과 모양과 프로그램에 적힌 수와 일어난 차례만 있고, 입력과 가중치의 칸은 없기 때문이다. `Log(…, cells=True)` 와 `--inputs <폴더>` 를 주면 입력의 칸도 견준다. 다르게 자르거나 반올림한 가중치를 찾는다.

아직 아는 연산이 적고 ([목록, 영어](../../crates/compiler/follow/README.md)), PyTorch 2.14 부터 2.16 까지에서 된다. 기록의 꼴은 [도구 참고 (영어)](../tools-reference.md#following-a-run) 에 있다. 장치 하나의 모듈에서 기록까지 처음부터 끝까지 가는 예는 [Llama 층의 MLP (영어)](../../examples/llama-mlp/README.md) 다.

## 시간이 어디로 가는가

`moonlet time` 은 시스템을 10 번 돌려 장치마다 명령마다 걸린 시간을 알려 준다. 마지막 줄은 같은 수와 더 자세한 수를 담은 JSON 인데 여기서는 뺐다.

```console
$ moonlet time examples/matmul-2-chips.system.moonlet --random 1 | sed '$d'
These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.
2 devices, 10 runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter

device  instruction                            median  middle half  waiting   own  waits for
0       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
0       chip:ld2      load (read file)            5.1      5.0–5.1            5.1
0       chip:m1       matmul (compute)            2.5      2.3–2.7            2.5
0       nvswitch:ar1  all_reduce (collective)    19.1    18.3–21.5      3.3  15.6  device 1
1       chip:ld1      load (read file)           10.4    10.3–10.7           10.4
1       chip:ld2      load (read file)            5.1      5.0–5.7            5.1
1       chip:m1       matmul (compute)            2.7      2.3–3.1            2.7
1       nvswitch:ar1  all_reduce (collective)    19.9    18.4–21.7      0.0  19.9

device   all  files  compute  waiting  moving  rest   memory  values
0       39.1   15.5      2.5      3.3    15.6   2.1  4.7 MiB  2.0 KiB at nvswitch:ar1
1       39.7   15.5      2.7      0.0    19.9   1.6  4.8 MiB  2.0 KiB at nvswitch:ar1
memory: the most that the process had, with the program itself; values: the most that the values of the program need at once

longest without waiting and files: nvswitch:ar1 on device 1, 19.9 µs
a whole run: 42.5 µs (41.7–44.4)
  without clocks at the lines: 48.0 µs (40.6–53.5); reading the clocks takes at most 0.1 µs per device
not in it: 2987.5 µs to start the processes, to check the programs, and to connect
```

`own` 은 기다린 시간을 뺀 것, 곧 계산하거나 데이터를 옮긴 시간이다. pipeline 에서는 `waits for` 를 따라가면 다른 장치를 붙잡고 있는 장치가 나온다.

**이 시간은 컴퓨터 한 대의 CPU 와 loopback 통신의 것이다.** 실제 장비에서는 비율이 다르므로, 거기서 어느 배치가 나은지는 알려 주지 않는다. 기다림과 JSON 의 뜻은 [도구 참고 (영어)](../tools-reference.md#times) 에 있다.

명령마다의 바이트와 곱셈에서 다른 하드웨어의 시간을 어림하려면 [`moonlet-cost`](../../crates/compiler/cost/README.ko.md) 를 본다.
