# Hourly grid inputs

VERIFIED on 2026-12-31 against the US Energy Information Administration
[Form EIA-930 balance files](https://www.eia.gov/electricity/930-content/about.html).
The committed CSVs are byte copies of the same filenames in `/tmp/sota-data/`.
The vintage is calendar 2025, with the following upstream snapshots as
retrieved on 2026-12-31. The original extraction date is unknown.

| EIA file | SHA-256 |
|---|---|
| [January–June](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv) | `fac4bb991dfa1dab3b4b35300ccab54ac99be13a40ce91954db8ddafb2816242` |
| [July–December](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv) | `1146158b972439db7c7f4cc7d0491e07644ddbf244d03b8ecb44cb2c833d10f1` |

| CSV | Authority | Data rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| [ercot_hourly_2025.csv](ercot_hourly_2025.csv) | ERCO | 8,760 | 6 | `7ff15391e0ea0ff50f24298d3a98f6972095cd49f5e2ae492b4737e8905de84b` |
| [pjm_hourly_2025.csv](pjm_hourly_2025.csv) | PJM | 8,760 | 6 | `3371983e72c79b7cb89eba35afe283fd5b2a920195d5895cc5626bee0bb9aa17` |

Filter by balancing authority, order by UTC hour end and number from zero
(`hour_idx`). Subtract seven hours for ERCO or six for PJM from the UTC
end to obtain the **start** in fixed local standard time (`lst_timestamp`).
Both series cover January 1 00:00 through December 31 23:00 inclusive.

`demand_mw` is adjusted demand. `wind_mw` and `solar_mw` are adjusted net
generation **without integrated battery storage** for those fuels.
`vre_mw` is their decimal sum. Every nonblank source value in the three
series and every timestamp was checked against the upstream files.

All three fields were blank on December 5 in ERCO (indices 8112–8135)
and November 2 at 23:00 in PJM (7343). These staged values are linear
interpolations between the two adjacent complete hours, verified in decimal
arithmetic. All calculations retain the fills. Net load here means demand
less these two generation series. These are grid observations, not river flows.
