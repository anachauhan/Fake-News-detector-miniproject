import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Loading the raw datasets
true_df = pd.read_csv("E:/fake-news-detector/data/True.csv")
fake_df = pd.read_csv("E:/fake-news-detector/data/Fake.csv")

print(f"Real_News shape = {true_df.shape}")
print(f"Fake_News shape = {fake_df.shape}")


print("Real news sample : ")
print(true_df.head(10))

#adding labels
true_df['label'] = 0
fake_df['label'] = 1

df = pd.concat([true_df , fake_df] , ignore_index=True)
#shuffling
df = df.sample(frac = 1 , random_state = 42).reset_index(drop = True)


print("\nDataset Class Distribution: ")
print(df['label'].value_counts())


plt.figure(figsize = (10,5))
sns.countplot(x ="subject" , hue = "label" , data = df)
plt.title("News Count by Subject and Authenticity")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()


final_df = df[['text' , 'label']]
final_df = final_df.dropna(subset=['text'])

final_df.to_csv("E:/fake-news-detector/data/news_dataset.csv", index = False)
