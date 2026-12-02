# Tollgate — Real-Time Transaction Risk Engine

[![CI](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Tollgate is an end-to-end, locally reproducible card-fraud risk engine designed around sub-50 ms p99 scoring latency, point-in-time feature parity, cost-based decisions, delayed-label learning, drift monitoring, and out-of-process shadow deployment.

> **Status:** Active development. Follow progress across milestones and issues.

## Quickstart

```bash
uv sync --group dev
uv run pytest
```

## License

[MIT](LICENSE)
