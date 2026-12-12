import argparse
from pathlib import Path

from .io import choose_device, read_condition, write_png


def main(argv=None):
    parser = argparse.ArgumentParser(description="Complete a partially observed 512 × 512 endoscopy canvas.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True, help="White pixels indicate missing tissue.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--emcad", type=Path, help="Path to the upstream EMCAD checkout.")
    parser.add_argument("--visible-weights", type=Path)
    parser.add_argument("--geometry-weights", type=Path)
    parser.add_argument("--appearance-weights", type=Path)
    parser.add_argument("--backbone", type=Path, help="Local Polyp-Gen Diffusers snapshot.")
    parser.add_argument("--encoder-device", help="Optional device for the VAE, such as cuda:1.")
    parser.add_argument("--frozen", action="store_true", help="Run the frozen Polyp-Gen appearance control.")
    parser.add_argument("--harmonization", choices=("controlled", "natural", "none"), default="controlled")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    geometry = (args.emcad, args.visible_weights, args.geometry_weights)
    appearance = args.appearance_weights is not None or args.frozen
    if any(geometry) and not all(geometry):
        parser.error("Geometry needs --emcad, --visible-weights, and --geometry-weights.")
    if not any(geometry) and not appearance:
        parser.error("Provide geometry inputs or an appearance checkpoint.")
    if args.frozen and args.appearance_weights:
        parser.error("Choose either --frozen or --appearance-weights.")
    condition, missing = read_condition(args.image, args.mask)
    device = choose_device(args.device)

    if all(geometry):
        from .geometry import load_amodal, load_visible, predict_amodal, predict_visible

        visible_model, metadata = load_visible(args.visible_weights, args.emcad, device)
        visible = predict_visible(visible_model, metadata, condition, missing)
        del visible_model
        amodal_model = load_amodal(args.geometry_weights, device)
        amodal = predict_amodal(amodal_model, condition, visible, missing)
        del amodal_model
        write_png(args.output / "visible.png", visible)
        write_png(args.output / "amodal.png", amodal)

    if appearance:
        from .appearance import load_generator
        from .harmonization import harmonize_natural, harmonize_u8

        encoder_device = choose_device(args.encoder_device) if args.encoder_device else None
        generate = load_generator(args.appearance_weights, args.backbone, device, frozen=args.frozen,
                                  encoder_device=encoder_device)
        rgb = generate(condition, missing, args.seed)
        write_png(args.output / "raw.png", rgb)
        if args.harmonization == "controlled":
            rgb = harmonize_u8(rgb, missing, condition)
        elif args.harmonization == "natural":
            rgb = harmonize_natural(rgb, missing, ~missing)
        write_png(args.output / "completed.png", rgb)


if __name__ == "__main__":
    main()
