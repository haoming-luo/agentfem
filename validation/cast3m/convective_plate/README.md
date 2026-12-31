# T4 · convection on two sides

[ther8](https://github.com/cast3m/cast3m/blob/66c53ced90cd00ae9cda59f99693a7b8d7daca39/dgibi/ther8.dgibi)
uses a 0.6 m × 1 m plate, k = 52 W/(m K), 3 × 5 Q8 cells, insulated
left side and a 100 K rise below. The right and upper edges see a film
coefficient of 750 W/(m² K). Measure the rise at (0.6, 0.2) m:
18.3 K ±5%. Independent separation of variables gives 18.253757 K.

```bash
agentfem check
agentfem run --require-verified --run-id base
agentfem run --require-verified --run-id half -- --rise 50
agentfem run --require-verified --run-id wrong -- --omit-side
```

The installed solution gives 17.894927 K. Halving the bottom rise halves
every nodal rise. Omitting the right film turns the problem into 1D:
100 (1 − y/(1 + 52/750)) K, or 81.296758 K at the probe. Verify that
whole field, and **reject** it against T4 (exit 3). See the
[combined field readback](../temperature_wave/README.md).
