from model_analyzer import ModelAnalyzer
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("model_id", type=str, help="model id")
parser.add_argument(
    "hardware",
    type=str,
    help="name of hardware, for example nvidia_V100 or nvidia_A6000",
)
parser.add_argument("--config_file", type=str, default=None, help="config file")
parser.add_argument("--batchsize", type=int, default=1, help="batch size")
parser.add_argument("--seqlen", type=int, default=1024, help="number of generated tokens, including the first token")
parser.add_argument("--promptlen", type=int, default=128, help="prompt sequence length")
parser.add_argument("--w_bit", type=int, default=16, help="weight bitwidth")
parser.add_argument("--a_bit", type=int, default=16, help="temporary activation bitwidth")
parser.add_argument("--kv_bit", type=int, default=16, help="kv cache bitwidth")
parser.add_argument("--use_flashattention", action="store_true", help="use flash attention")
parser.add_argument(
    "--tp-size",
    type=int,
    default=1,
    help="the number of devices for tensor parallelism to use"
)
parser.add_argument("--link-gbps", type=float, default=0,
                    help="Effective one-way GB/s per rank (0: report bytes only)")
parser.add_argument("--compute-efficiency", type=float, default=1.0,
                    help="Fraction of peak compute rate, in (0, 1]")
parser.add_argument("--bandwidth-efficiency", type=float, default=1.0,
                    help="Fraction of peak memory bandwidth, in (0, 1]")
args = parser.parse_args()

analyzer = ModelAnalyzer(
    args.model_id, args.hardware, args.config_file,
    compute_efficiency=args.compute_efficiency,
    bandwidth_efficiency=args.bandwidth_efficiency,
)
ret = analyzer.analyze_generate_task(
    args.promptlen,
    args.seqlen,
    args.batchsize,
    args.w_bit,
    args.a_bit,
    args.kv_bit,
    args.use_flashattention,
    tp_size=args.tp_size,
    link_gbps=args.link_gbps,
)
elapse = ret["inference_time"]
prefill_elapse = ret["prefill_time"]
print(f"{args.hardware}: 1st token latency {prefill_elapse:.6g} s, total latency {elapse:.6g} s, throughput {ret['throughput']:.2f} Token/sec")
