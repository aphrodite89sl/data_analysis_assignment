# Data Analysis Assignment
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 50)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 50)
    
    try:
        # Load the Iris dataset
        iris = load_iris()
        
        # Create DataFrame
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\nFirst 5 rows of the dataset:")
        print(df.head())
        
        # Explore structure
        print("\nDataset information:")
        print(df.info())
        
        print("\nData types:")
        print(df.dtypes)
        
        # Check for missing values
        print("\nMissing values:")
        print(df.isnull().sum())
        
        # Since Iris dataset is clean, we'll demonstrate cleaning with a hypothetical scenario
        print("\nNo missing values found in this dataset.")
        print("If there were missing values, we would use:")
        print("- df.fillna() to fill missing values")
        print("- df.dropna() to remove rows with missing values")
        
        return df
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 50)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 50)
    
    # Basic statistics
    print("Basic statistics for numerical columns:")
    print(df.describe())
    
    # Group by species and compute means
    print("\nMean values grouped by species:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional analysis - find patterns
    print("\nPatterns and Findings:")
    print("1. Setosa species generally has smaller measurements")
    print("2. Virginica has the largest petal dimensions")
    print("3. Versicolor falls in between setosa and virginica")
    
    # Correlation analysis
    print("\nCorrelation between numerical features:")
    numerical_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numerical_df.corr()
    print(correlation_matrix)
    
    return species_means

def create_visualizations(df, species_means):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 50)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 50)
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis - Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Line chart - Trends across species (using index as pseudo-time)
    print("Creating Line Chart...")
    axes[0, 0].plot(species_means.T)  # Transpose to have features on x-axis
    axes[0, 0].set_title('Feature Trends Across Species', fontweight='bold')
    axes[0, 0].set_xlabel('Features')
    axes[0, 0].set_ylabel('Mean Values (cm)')
    axes[0, 0].legend(species_means.index)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Bar chart - Comparison of sepal length across species
    print("Creating Bar Chart...")
    species_means['sepal length (cm)'].plot(kind='bar', ax=axes[0, 1], color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[0, 1].set_title('Average Sepal Length by Species', fontweight='bold')
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Sepal Length (cm)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Histogram - Distribution of petal length
    print("Creating Histogram...")
    axes[1, 0].hist(df['petal length (cm)'], bins=15, alpha=0.7, color='purple', edgecolor='black')
    axes[1, 0].set_title('Distribution of Petal Length', fontweight='bold')
    axes[1, 0].set_xlabel('Petal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Scatter plot - Sepal length vs Petal length
    print("Creating Scatter Plot...")
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        axes[1, 1].scatter(species_data['sepal length (cm)'], 
                          species_data['petal length (cm)'], 
                          label=species, 
                          alpha=0.7,
                          color=colors[species])
    
    axes[1, 1].set_title('Sepal Length vs Petal Length', fontweight='bold')
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional visualization using seaborn
    print("\nCreating Additional Seaborn Visualization...")
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='species', y='sepal width (cm)')
    plt.title('Sepal Width Distribution by Species', fontweight='bold')
    plt.xlabel('Species')
    plt.ylabel('Sepal Width (cm)')
    plt.tight_layout()
    plt.savefig('sepal_width_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    Main function to run the complete analysis
    """
    print("DATA ANALYSIS ASSIGNMENT")
    print("Iris Dataset Analysis")
    print("=" * 50)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    
    if df is not None:
        # Task 2: Basic data analysis
        species_means = basic_data_analysis(df)
        
        # Task 3: Create visualizations
        create_visualizations(df, species_means)
        
        print("\n" + "=" * 50)
        print("ASSIGNMENT COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("Files created:")
        print("- iris_analysis_visualizations.png")
        print("- sepal_width_boxplot.png")
        print("\nKey Findings:")
        print("1. Three distinct species clusters visible in scatter plots")
        print("2. Setosa has significantly smaller petals")
        print("3. Strong correlation between petal length and width")
        print("4. Virginica has the largest overall measurements")
    else:
        print("Failed to load dataset. Please check the error message above.")

# Run the analysis
if __name__ == "__main__":
    main()