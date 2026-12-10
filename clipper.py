def detect_facecam_crop(
    video_path: str, start_time: float, end_time: float, cam_position: str
) -> str:
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return fallback_cam_crop(1920, 1080, cam_position)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        if not hasattr(cv2, "CascadeClassifier"):
            cap.release()
            return fallback_cam_crop(width, height, cam_position)

        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        face_cascade = cv2.CascadeClassifier(cascade_path)

        candidate_positions = (
            ["bottom-left", "bottom-right", "top-left", "top-right"]
            if cam_position == "auto"
            else [cam_position]
        )

        detections_by_pos = {pos: [] for pos in candidate_positions}
        sample_count = 14
        duration = max(1.0, end_time - start_time)

        for idx in range(sample_count):
            ts = start_time + (duration * (idx + 0.5) / sample_count)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            for pos in candidate_positions:
                qx1, qy1, qx2, qy2 = get_quadrant_bounds(width, height, pos)
                roi = gray[qy1:qy2, qx1:qx2]
                faces = face_cascade.detectMultiScale(
                    roi,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(42, 42),
                )
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
                    detections_by_pos[pos].append((qx1 + fx, qy1 + fy, fw, fh))

        cap.release()

        best_pos = max(candidate_positions, key=lambda p: len(detections_by_pos[p]))
        best_faces = detections_by_pos[best_pos]

        if not best_faces:
            print(f"Wajah tidak terdeteksi otomatis, memakai crop preset [{best_pos}].")
            return fallback_cam_crop(width, height, best_pos)

        med_fx = statistics.median(f[0] for f in best_faces)
        med_fy = statistics.median(f[1] for f in best_faces)
        med_fw = statistics.median(f[2] for f in best_faces)
        med_fh = statistics.median(f[3] for f in best_faces)

        face_cx = med_fx + (med_fw / 2.0)
        face_cy = med_fy + (med_fh / 2.0)

        target_ar = 1080.0 / 760.0
        crop_h = int(round(max(med_fh * 3.1, 0.25 * height)))
        crop_h = min(crop_h, int(0.46 * height))
        crop_w = int(round(crop_h * target_ar))

        if crop_w > width:
            crop_w = width
            crop_h = int(round(crop_w / target_ar))

        x1 = int(round(face_cx - (crop_w / 2.0)))
        y1 = int(round(face_cy - (crop_h * 0.43)))

        x1 = max(0, min(width - crop_w, x1))
        y1 = max(0, min(height - crop_h, y1))

        print(
            f"Facecam locked [{best_pos}] ({len(best_faces)}/{sample_count} frame): "
            f"crop={crop_w}:{crop_h}:{x1}:{y1}"
        )
        return f"crop={crop_w}:{crop_h}:{x1}:{y1}"
    except Exception as err:
        print(f"Deteksi wajah fallback karena error: {err}")
        return fallback_cam_crop(1920, 1080, cam_position)
