# Student iteration 0

The independent student selected `D0.1+D0.2`. The exact evaluated source at Forge commit `80554e7e84efa1b9376e28d10bfcb72ba24d2d10` shares split record addressing between the producer and merge and requests FP32 output explicitly for both dot operations.

Forge job `1796498853` passed and timed all 38 workloads on the assigned B200. Its local score of 0.9810 and device geomean of 8.7 µs match seed job `1796497647` at reporting precision. The candidate establishes a full-workload correctness result for the change. Keep the measured seed as the performance baseline. [Locked B200 measurements](full-b200-result.json)

The student also tested the seed's split reducer with a late-page V impulse on the `wl37` fixture and a synthetic 513-key partition tail. This check passed in job `1796498742`, with maximum error 9.54e-7. [Probe source](split_dataflow.py) · [Probe result](split-dataflow-result.json)

To reproduce the full benchmark, place the exact `submission.py` bytes in `kernel.py` in a copy of the repaired full-workload card and submit the corresponding branch through Forge with `--mode all`. To reproduce the split probe, use the seed and place the probe under `notes/` in the same card, then submit `--mode 'cmd:python3 notes/split_dataflow.py'`. The assigned GPU runs through the shared native lock in both cases.

The supervisor briefly reported the assigned GPU unavailable during the benchmark. The local controller stopped and the independently running GPU job completed from its original branch. The native checkpoint retained the in-flight job ID for adoption on resume.
