from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("FurnitureBigData")
    .master("local[*]")
    .getOrCreate()
)

data = [
    ("VT001", "Go MDF", 100),
    ("VT002", "Van plywood", 80),
    ("VT003", "Vai bo", 50)
]

columns = ["material_id", "material_name", "quantity"]

df = spark.createDataFrame(data, columns)

df.show()

print("Tong so dong:", df.count())

spark.stop()
