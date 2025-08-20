def show_images(input_imgs, generated_imgs, target_imgs, n=4):
    """
    Displays input, generated, and target images side-by-side.

    Args:
        input_imgs: batch of input images (tensor, normalized [-1,1])
        generated_imgs: batch of generated images (tensor, normalized [-1,1])
        target_imgs: batch of ground truth images (tensor, normalized [-1,1])
        n: number of samples to display
    """
    input_imgs = input_imgs[:n].cpu().detach() * 0.5 + 0.5  # Denormalize to [0,1]
    generated_imgs = generated_imgs[:n].cpu().detach() * 0.5 + 0.5
    target_imgs = target_imgs[:n].cpu().detach() * 0.5 + 0.5

    fig, axs = plt.subplots(n, 3, figsize=(12, 4*n))
    for i in range(n):
        axs[i,0].imshow(input_imgs[i].permute(1,2,0))
        axs[i,0].set_title("Input (Low Quality)")
        axs[i,0].axis('off')

        axs[i,1].imshow(generated_imgs[i].permute(1,2,0))
        axs[i,1].set_title("Generated (Enhanced)")
        axs[i,1].axis('off')

        axs[i,2].imshow(target_imgs[i].permute(1,2,0))
        axs[i,2].set_title("Ground Truth (High Quality)")
        axs[i,2].axis('off')

    plt.tight_layout()
    plt.show()
