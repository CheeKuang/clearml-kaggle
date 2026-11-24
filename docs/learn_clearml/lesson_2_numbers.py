"""Lesson 2: send numbers.   python docs/learn_clearml/lesson_2_numbers.py"""
import math

from clearml import Task

task = Task.init(project_name="learn-clearml", task_name="lesson 2: numbers")
logger = task.get_logger()

for epoch in range(5):
    iou = round(0.6 * (1 - math.exp(-(epoch + 1) / 2)), 3)      # a made-up road IoU: rises, then flattens
    loss = round(1 - iou, 3)
    logger.report_scalar(title="val", series="iou", value=iou, iteration=epoch)       # one point of a curve
    logger.report_scalar(title="train", series="loss", value=loss, iteration=epoch)
    print(f"epoch {epoch}: iou {iou}  loss {loss}")

logger.report_single_value(name="best_val_iou", value=iou)                           # one number, no curve
print("task id:", task.id)
