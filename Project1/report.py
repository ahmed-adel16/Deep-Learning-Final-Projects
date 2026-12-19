"""Run after notebook 01 for a draft or after 03 for measured results."""
from pathlib import Path
import pandas as pd
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, PageBreak
from reportlab.lib.utils import ImageReader

styles = getSampleStyleSheet()
story = []
def heading(s):
    story.append(Paragraph(s, styles['Heading2']))
def paragraph(s):
    story.append(Paragraph(s, styles['BodyText']))
def picture(file, width):
    w, h = ImageReader(file).getSize()
    story.append(Image(file, width, width*h/w))

def grid(frame):
    rows = [frame.columns.tolist()] + frame.round(4).astype(str).values.tolist()
    story.append(Table(rows, style=[('FONTSIZE',(0,0),(-1,-1),8),
                                   ('BACKGROUND',(0,0),(-1,0),'#d6e9fa')]))

complete = Path('results.csv').exists()
story.append(Paragraph('Classifying 104 flower species', styles['Title']))
if not complete:
    heading('Methodology draft | Results pending')
heading('Dataset and preparation')
paragraph('The course version of Petals to the Metal contains 12,753 training PNGs and 3,712 separate test PNGs. Folder numbers 0 through 103 index Classes.txt. A stratified split with seed 42 assigns 10,202 images to training and 2,551 to validation. We resize RGB inputs to 224 by 224, scale pixels to [0, 1] and normalize each channel with ImageNet statistics. Augmented runs flip training images horizontally and rotate them up to 15 degrees.')
picture('samples.png', 395)
picture('distribution.png', 450)
story.append(PageBreak())
heading('Model design')
paragraph('The custom CNN learns from random weights. Each block uses a 3 by 3 convolution, batch normalization, ReLU and max pooling. Channels increase from 32 to 64 to 128. Global average pooling summarizes each channel. Dropout precedes a linear layer with 104 scores. Cross entropy penalizes low probability on the correct class.')
paragraph('VGG11 stacks small filters, ResNet18 adds residual shortcuts and GoogLeNet uses parallel branches at different scales. We replace the ImageNet classifiers with dropout and a linear layer. VGG also uses global average pooling to reduce memory. First only the new head learns. Next we restore the best frozen epoch and update the head and the last feature block together. The selected blocks are VGG block 5, ResNet layer4 and GoogLeNet inception5b. Earlier layers retain generic visual features.')
heading('Planned comparisons')
paragraph('Adam updates batches of 16 for three epochs per stage. The baseline uses learning rate 0.001 and dropout 0.3. Separate trials reduce the rate to 0.0003 or increase dropout to 0.5. The custom model runs with and without augmentation. Each pretrained CNN uses augmentation for both stages. We rank checkpoints by validation accuracy. The ensemble averages the four probability vectors.')
paragraph('Qwen/Qwen2.5-VL-3B-Instruct receives either a short naming instruction or the full list of allowed labels. Validation accuracy determines the prompt. We ignore case and surrounding whitespace. Other unmatched answers count as errors. Generating text sequentially requires the language model and vision encoder in memory. The full list also increases the input length.')
heading('Evaluation and limitations')
paragraph('Accuracy measures the fraction correct. Macro F1 averages class scores equally, including rare flowers. Inference time includes preprocessing and excludes model loading. Qwen processes one image at a time while CNNs use batches. The ensemble cost includes four separate passes. A single split and a short training budget limit conclusions about generalization and convergence.')
if complete:
    results = pd.read_csv('results.csv')
    logs = pd.read_csv('history.csv')
    groups = ['name','stage','lr','dropout','augment']
    summary = logs.groupby(groups, as_index=False).agg(accuracy=('val_acc','max'), seconds=('seconds','sum'))
    story.append(PageBreak())
    heading('Best validation accuracy by configuration')
    grid(summary)
    heading('What changed on validation?')
    for name, group in summary.groupby('name'):
        def compare(column, first, second, description):
            keys = [k for k in groups if k != column]
            paired = group.pivot(index=keys, columns=column, values='accuracy')
            differences = (paired[second] - paired[first]).dropna()
            return f'{description} {100*differences.mean():+.2f} points'
        changes = [compare('lr', .001, .0003, 'reducing the learning rate'),
                   compare('dropout', .3, .5, 'raising dropout')]
        if name == 'Custom':
            changes.append(compare('augment', False, True, 'adding augmentation'))
        else:
            changes.append(compare('stage', 'frozen', 'fine', 'fine-tuning'))
        paragraph(name + ' mean change across matched settings, ' + ', '.join(changes) + '.')
    story.append(PageBreak())
    heading('Final test results')
    grid(results.drop(columns='confused'))
    cnn = results.iloc[:4].sort_values('accuracy').iloc[-1]
    delta = results.iloc[4].accuracy - cnn.accuracy
    paragraph(f"The ensemble scored {delta*100:+.2f} percentage points relative to {cnn.model}, the strongest individual CNN on this test set.")
    heading('Zero-shot validation')
    for key in ['basic','constrained']:
        ans = pd.read_csv(f'qwen_validation_{key}.csv')
        labels = pd.read_csv('validation.csv').label
        paragraph(f'{key} accuracy {(ans.prediction == labels).mean():.2%}, invalid {(ans.prediction == -1).mean():.2%}.')
    heading('Interpretation')
    q = results[results.model == 'Qwen'].iloc[0]
    paragraph(f"Qwen used {q.ms_per_image:.1f} ms per photo and returned {q.invalid:.2%} invalid answers. The remaining {max(0,1-q.accuracy-q.invalid):.2%} of all answers were valid names assigned to the wrong flower.")
    paragraph('Compare the examples on the following pages for similar colors, petal shapes and backgrounds. These are possible explanations for errors. A confusion count alone cannot establish the cause.')
    for row in results.itertuples():
        story.append(PageBreak())
        heading(row.model)
        paragraph('Frequent errors (true to predicted) ' + str(row.confused))
        picture(row.model+'_examples.png', 355)
        picture(row.model+'_matrix.png', 370)
    for file in sorted(Path('runs').glob('*.png')):
        heading(file.stem)
        picture(str(file), 425)
SimpleDocTemplate('Report.pdf' if complete else 'Methodology_Draft.pdf').build(story)
