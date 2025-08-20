G_losses, D_losses = [], []

for epoch in range(num_epochs):
    for i, (img_low, img_high) in enumerate(dataloader):
        # Training steps here...

        # Append losses for plotting
        G_losses.append(loss_G.item())
        D_losses.append(loss_D.item())

        # Every 500 batches, visualize outputs
        if i % 500 == 0:
            generator.eval()
            with torch.no_grad():
                fake_imgs = generator(img_low.to(device))
            show_images(img_low, fake_imgs, img_high, n=3)
            generator.train()

# After training
plot_losses(G_losses, D_losses)
