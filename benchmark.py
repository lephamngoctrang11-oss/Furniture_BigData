from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
KEYS = ["material", "week"]


def benchmark(spark, sizes, repeats):
    rows = []
    for size in sizes:
        ids = np.arange(size, dtype=np.int64)
        local = pd.DataFrame({
            "material": ids % 97, "day": (ids // 97) % 182,
            "quantity": (ids * 17) % 1000 + 1,
        })
        distributed = spark.range(size).selectExpr(
            "id % 97 AS material", "CAST(id DIV 97 AS BIGINT) % 182 AS day",
            "(id * 17) % 1000 + 1 AS quantity",
        ).cache()
        try:
            distributed.count()
            distributed.createOrReplaceTempView("benchmark_input")

            def spark_query():
                return spark.sql("""
                    SELECT material, day DIV 7 AS week, sum(quantity) AS total
                    FROM benchmark_input GROUP BY material, day DIV 7
                """).collect()

            def pandas_query():
                return local.assign(week=local["day"] // 7).groupby(KEYS)["quantity"].sum()

            spark_totals = {(row.material, row.week): row.total for row in spark_query()}
            if spark_totals != pandas_query().to_dict():
                raise AssertionError(f"Kết quả Spark/Pandas khác nhau ở quy mô {size:,} dòng.")

            durations = {"Spark SQL": [], "Pandas": []}
            queries = [("Spark SQL", spark_query), ("Pandas", pandas_query)]
            for trial in range(repeats):
                for name, query in queries[::1 if trial % 2 == 0 else -1]:
                    start = perf_counter()
                    query()
                    durations[name].append(perf_counter() - start)
            rows.append({
                "rows": size, "groups": len(spark_totals), "repeats": repeats,
                "spark_seconds": np.median(durations["Spark SQL"]),
                "pandas_seconds": np.median(durations["Pandas"]),
                "spark_min_seconds": min(durations["Spark SQL"]),
                "spark_max_seconds": max(durations["Spark SQL"]),
                "pandas_min_seconds": min(durations["Pandas"]),
                "pandas_max_seconds": max(durations["Pandas"]),
            })
        finally:
            spark.catalog.dropTempView("benchmark_input")
            distributed.unpersist()
    return pd.DataFrame(rows)
