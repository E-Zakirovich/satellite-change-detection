from model.data_pipeline import DataPipeline
import model.configs as get

pipe = DataPipeline()

names = pipe._list_names(get.train_folder)
a, b, c = pipe.load()


print("total number of names",len(names))
print("10 of them")
print(names[:10])

print("\nDATA")

print("train: ", a[0][:10])
print("val", b[0][:10])
print("test", b[0][:10])