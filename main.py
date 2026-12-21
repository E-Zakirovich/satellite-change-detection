from model.data_pipeline import DataPipeline


def main():
    pipe = DataPipeline()
    names = pipe._list_names(pipe.train_folder)
    print("images in train folder:", len(names), names[:10])

    train, val, test = pipe.load()
    print("items:", len(train.dataset), len(val.dataset), len(test.dataset))

    before, after, label = next(iter(train))
    print("train batch:", before.shape, after.shape, label.shape, label.unique())

    before, after, label = next(iter(val))
    print("val batch:", before.shape, label.shape)

    before, after, label = next(iter(test))
    print("test batch:", before.shape, label.shape)


if __name__ == "__main__":
    main()